import math

def official_resize_image(image):
    area = 5760000
    if image.width * image.height != area:
        ratio = (area / (image.width * image.height)) ** .5
        image = image.resize((int(image.width * ratio), int(image.height * ratio)))
    return image

def cosine_learning_rate(update, peak, warmup, total):
    assert 1 <= update <= total and warmup > 0
    if update <= warmup:
        return peak * update / warmup
    progress = (update - warmup) / (total - warmup)
    return peak * .5 * (1. + math.cos(math.pi * progress))
