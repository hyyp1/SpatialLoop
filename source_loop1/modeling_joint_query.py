"""Plan/plan/point joint_query_v1: post-merger patches, two joint attention blocks."""
import copy
from functools import partial
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionBlock, apply_rotary_pos_emb_vision
from modeling_gui_actor import Qwen3VLGUIActor

class JointQueryBlock(nn.Module):
    def __init__(self, config, chunk_rows=128, latent_tokens=3):
        super().__init__()
        self.block = Qwen3VLVisionBlock(copy.deepcopy(config))
        self.chunk_rows = chunk_rows
        self.latent_tokens = latent_tokens

    def forward(self, hidden, cos, sin):
        attn = self.block.attn
        latent_tokens = self.latent_tokens
        q,k,v = attn.qkv(self.block.norm1(hidden)).reshape(len(hidden),3,attn.num_heads,-1).permute(1,2,0,3).unbind(0)
        # The query has no invented position; RoPE applies only to patch-patch scores.
        qp,kp = apply_rotary_pos_emb_vision(q.transpose(0,1)[latent_tokens:], k.transpose(0,1)[latent_tokens:], cos, sin)
        qp,kp = qp.transpose(0,1),kp.transpose(0,1)
        def attend(q,k,v,qp,kp,start,end):
            with torch.autocast(device_type=q.device.type,enabled=False):
                if start == 0:
                    scores = q[:,:latent_tokens].float() @ k.float().transpose(-1,-2)
                else:
                    query_col = q[:,start:end].float() @ k[:,:latent_tokens].float().transpose(-1,-2)
                    patch_cols = qp[:,start-latent_tokens:end-latent_tokens].float() @ kp.float().transpose(-1,-2)
                    scores = torch.cat((query_col,patch_cols),-1)
                probabilities = (scores * attn.scaling).softmax(-1).to(v.dtype)
            return probabilities @ v
        chunks=[]
        spans=[(0,latent_tokens)]+[(i,min(i+self.chunk_rows,len(hidden))) for i in range(latent_tokens,len(hidden),self.chunk_rows)]
        for start,end in spans:
            fn=partial(attend,start=start,end=end)
            if self.training and torch.is_grad_enabled():
                chunks.append(checkpoint(fn,q,k,v,qp,kp,use_reentrant=False))
            else:
                chunks.append(fn(q,k,v,qp,kp))
        attended=torch.cat(chunks,1).transpose(0,1).reshape_as(hidden)
        hidden=hidden+attn.proj(attended)
        return hidden+self.block.mlp(self.block.norm2(hidden))

class JointQueryHead(nn.Module):
    def __init__(self,config):
        super().__init__()
        self.latent_tokens = getattr(config, 'latent_tokens', 3)
        self.visual_proj=nn.Linear(config.vision_config.out_hidden_size,config.vision_config.hidden_size,bias=False)
        self.condition_proj=nn.Linear(self.latent_tokens*config.text_config.hidden_size,self.latent_tokens*config.vision_config.hidden_size,bias=False)
        self.decoder=nn.ModuleList([JointQueryBlock(config.vision_config, latent_tokens=self.latent_tokens) for _ in range(2)])
        self.scoring_head=nn.LayerNorm(config.vision_config.hidden_size,eps=1e-6)
    def forward(self,patches,actor,cos,sin):
        assert actor.shape[0] == self.latent_tokens
        queries=self.condition_proj(actor.reshape(1,-1)).reshape(self.latent_tokens,-1)
        hidden=torch.cat((queries,self.visual_proj(patches)),0)
        for block in self.decoder:
            hidden=checkpoint(block,hidden,cos,sin,use_reentrant=False) if self.training and torch.is_grad_enabled() else block(hidden,cos,sin)
        hidden=self.scoring_head(hidden)
        with torch.autocast(device_type=hidden.device.type,enabled=False):
            query_logits = hidden[self.latent_tokens:].float() @ hidden[:self.latent_tokens].float().T
            return query_logits.mean(-1) / hidden.shape[-1]**0.5

class Qwen3VLJointQuery(Qwen3VLGUIActor):
    def __init__(self,config):
        super().__init__(config)
        self.multi_patch_pointer_head=JointQueryHead(config)
        self.post_init()
        latent_tokens = self.multi_patch_pointer_head.latent_tokens
        config.latent_tokens=latent_tokens
        config.decoder_type='joint_query_v1'
        config.query_aggregation='mean_patch_logits'
        config.feature='post-merger visual input embeddings; 2048-to-1024 projection'
        if latent_tokens == 1:
            config.actor_implementation=getattr(config, 'actor_implementation', 'joint_query_v1_postmerge_query1')
            config.query_interface=getattr(config, 'query_interface', 'one_causal_llm_latent_projected_to_one_query')
        else:
            config.actor_implementation='joint_query_v1_postmerge_query3_concat_mean_logits'
            config.query_interface='three_causal_llm_latents_query_query_query_concatenated_to_three_queries'
        config.lm_loss_weight=getattr(config, 'lm_loss_weight', 0.)
    @classmethod
    def from_qwen_pretrained(cls,path,processor,**kwargs):
        model=super().from_qwen_pretrained(path,processor,**kwargs)
        for target,source in zip(model.multi_patch_pointer_head.decoder,model.model.visual.blocks[-2:]):
            target.block.load_state_dict(source.state_dict(),strict=True)
        model.config.actor_implementation='joint_query_v1_postmerge_query3_concat_mean_logits'
        model.config.decoder_initialization='copy last two pretrained vision blocks'
        return model
    def _pointer_counts(self,grid):
        return grid.prod(-1)//self.config.vision_config.spatial_merge_size**2
    def _score_pointer(self,patches,actor,targets,grid):
        _,gh,gw=grid[0].tolist();merge=self.config.vision_config.spatial_merge_size
        assert gh%merge==0 and gw%merge==0
        mh,mw=gh//merge,gw//merge
        assert len(patches)==mh*mw and patches.shape[-1]==self.config.vision_config.out_hidden_size
        # Post-merger tokens are row-major; RoPE uses merged-cell centers in raw grid units.
        inv=self.model.visual.rotary_pos_emb.inv_freq
        rows=torch.arange(mh,device=inv.device,dtype=inv.dtype)*merge+(merge-1)/2
        cols=torch.arange(mw,device=inv.device,dtype=inv.dtype)*merge+(merge-1)/2
        rr,cc=torch.meshgrid(rows,cols,indexing='ij')
        coords=torch.stack((rr.flatten(),cc.flatten()),-1)
        rotary=(coords.unsqueeze(-1)*inv).flatten(1)
        rotary=torch.cat((rotary,rotary),-1)
        lt = self.multi_patch_pointer_head.latent_tokens
        assert len(actor) % lt == 0
        scores=torch.stack([checkpoint(self.multi_patch_pointer_head, patches, query, rotary.cos(), rotary.sin(), use_reentrant=False) if self.training and torch.is_grad_enabled() else self.multi_patch_pointer_head(patches, query, rotary.cos(), rotary.sin()) for query in actor.reshape(-1,lt,actor.shape[-1])])
        loss=None
        if targets is not None:
            assert targets.shape==scores.shape and (targets.sum(-1)>0).all()
            distribution=targets.float()/targets.float().sum(-1,keepdim=True)
            loss=F.kl_div(scores.log_softmax(-1),distribution,reduction='batchmean')
        return scores,loss
