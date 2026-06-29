
from src.callbacks.process.process_generic import prepare_interfield


def process_data(models, inputs, targets, meta_info, mode, args, field_max=float("inf")):
    # All this processing has already been done
    del targets['dist.ro']
    del targets['dist.lo']
    del targets['idx.ro']
    del targets['idx.lo']
    del targets['dist.or']
    del targets['dist.ol']
    del targets['idx.or']
    del targets['idx.ol']
    targets = prepare_interfield(targets, float('inf'))
    return inputs, targets, meta_info
