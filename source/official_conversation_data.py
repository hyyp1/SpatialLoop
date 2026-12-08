import io
import json
import sqlite3
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
from archive_storage import open_archive
from gui_actor_data import bbox_to_multi_patch
from third_party.gui_actor_reference.constants import grounding_system_message, chat_template, assistant_template


class OfficialConversations(Dataset):
    def __init__(self, root):
        self.root = Path(root)
        assert (self.root / 'COMPLETE').exists()
        self.metadata = json.loads((self.root / 'metadata.json').read_text())
        self.length = self.metadata['images']
        self.connection = None
        self.archives = {}

    def __len__(self):
        return self.length

    @property
    def lengths(self):
        with sqlite3.connect('file:' + str(self.root / 'train.sqlite') + '?mode=ro', uri=True) as db:
            return [r[0] for r in db.execute('SELECT length FROM samples ORDER BY id')]

    def __getitem__(self, index):
        if self.connection is None:
            self.connection = sqlite3.connect('file:' + str(self.root / 'train.sqlite') + '?mode=ro', uri=True)
        row = self.connection.execute('SELECT domain, member, conversation, actions FROM samples WHERE id=?', (index + 1,)).fetchone()
        assert row is not None
        domain, member, conv, actions = row
        if domain not in self.archives:
            source = self.metadata['source_root']
            if not Path(source).exists():
                source = source.replace('/mnt/data_n04/', '/home/huoyupeng/n04/', 1)
            self.archives[domain] = open_archive(source, domain)
        return dict(image_bytes=self.archives[domain].read(member), conversations=json.loads(conv), actions=actions, index=index, domain=domain)


class OfficialConversationCollator:
    def __init__(self, processor, latent_tokens=3):
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.latent_tokens = latent_tokens
        self.query_id = self.tokenizer.convert_tokens_to_ids('<action_query>')
        self.end_id = self.tokenizer.convert_tokens_to_ids('<|pointer_end|>')

    def __call__(self, rows):
        all_ids, all_labels, all_pixels, all_grids, targets, all_boxes = [], [], [], [], [], []
        for row in rows:
            source = io.BytesIO(row['image_bytes']) if 'image_bytes' in row else row['image']
            with Image.open(source) as handle:
                image = handle.convert('RGB')
            conv = row['conversations']
            assert conv[0]['from'] == 'human' and conv[0]['value'].count('<image>') == 1
            assert sum(x['value'].count('<image>') for x in conv) == 1
            system = self.tokenizer.apply_chat_template([dict(role='system', content=[dict(type='text', text=grounding_system_message)])], chat_template=chat_template, tokenize=False)
            ids = self.tokenizer.encode(system, add_special_tokens=False)
            labels = [-100] * len(ids)
            boxes = []
            pixels = grid = None
            for turn in conv:
                if turn['from'] == 'human':
                    if '<image>' in turn['value']:
                        content = [dict(type='image'), dict(type='text', text=turn['value'].replace('<image>', ''))]
                        text = self.tokenizer.apply_chat_template([dict(role='user', content=content)], chat_template=chat_template, tokenize=False)
                        encoded = self.processor(text=[text], images=[image], return_tensors='pt')
                        piece = encoded['input_ids'][0].tolist()
                        pixels, grid = encoded['pixel_values'], encoded['image_grid_thw']
                    else:
                        text = self.tokenizer.apply_chat_template([dict(role='user', content=[dict(type='text', text=turn['value'])])], chat_template=chat_template, tokenize=False)
                        piece = self.tokenizer.encode(text, add_special_tokens=False)
                    ids.extend(piece); labels.extend([-100] * len(piece))
                else:
                    assert turn['from'] == 'gpt' and turn.get('recipient', 'os') == 'os'
                    import re
                    matches = list(re.finditer(r'x=([0-9.]+), y=([0-9.]+)', turn['value']))
                    assert len(matches) == 1, turn
                    value = re.sub(r'x=([0-9.]+), y=([0-9.]+)', '<|pointer_start|>' + '<action_query>' * self.latent_tokens + '<|pointer_end|>', turn['value'])
                    message = dict(role='assistant', content=[dict(type='text', text=value)], recipient=turn.get('recipient', 'os'), end_turn=turn.get('end_turn', True))
                    text = self.tokenizer.apply_chat_template([message], chat_template=assistant_template, tokenize=False)
                    piece = self.tokenizer.encode(text, add_special_tokens=False)
                    assert piece.count(self.query_id) == self.latent_tokens
                    ids.extend(piece); labels.extend([-100 if x == self.end_id else x for x in piece])
                    boxes.append(turn['bbox_gt'])
            assert pixels is not None and grid is not None
            assert ids.count(self.query_id) == self.latent_tokens * row['actions'] == self.latent_tokens * len(boxes)
            # Match the official length check; stop instead of silently resampling an overlong example.
            visual_tokens = int(grid.prod()) // self.processor.image_processor.merge_size**2
            assert len(ids) + visual_tokens <= 24576, (row.get('index'), len(ids), visual_tokens)
            _, gh, gw = grid[0].tolist(); merge = self.processor.image_processor.merge_size
            targets.append(torch.stack([bbox_to_multi_patch(box, gh // merge, gw // merge) for box in boxes]))
            # Also compute exact 14x14 (gh x gw) pre-merger ground-truth masks for Loop-2 fine supervision!
            fine_targets = torch.stack([bbox_to_multi_patch(box, gh, gw) for box in boxes])
            all_ids.append(torch.tensor(ids)); all_labels.append(torch.tensor(labels))
            all_pixels.append(pixels); all_grids.append(grid); all_boxes.append(boxes)
            if 'all_fine_targets' not in locals():
                all_fine_targets = []
            all_fine_targets.append(fine_targets)
        input_ids = pad_sequence(all_ids, batch_first=True, padding_value=self.tokenizer.pad_token_id)
        labels = pad_sequence(all_labels, batch_first=True, padding_value=-100)
        attention = torch.zeros_like(input_ids)
        for i, ids in enumerate(all_ids): attention[i, :len(ids)] = 1
        batch = dict(input_ids=input_ids, attention_mask=attention, pixel_values=torch.cat(all_pixels), image_grid_thw=torch.cat(all_grids), mm_token_type_ids=(input_ids == 151655).long(), labels=labels, multi_patch_labels=targets, fine_multi_patch_labels=all_fine_targets)
        return dict(batch=batch, boxes=all_boxes)
