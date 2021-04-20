### Stage 3 (Offload parameters and optimizer)
**Fair warning**: This stuff is experimental. If you have issues let us know in the Issues section.

Also - many of these options will not work well or at all on anything other than stage 3.


Dependencies:
- deepspeed
- pytorch=10.2 to 11.1
- libaio-dev


on debian, you can install libaio-dev via apt:
`apt install -y libaio-dev`

```python
deepspeed_config = {
    "zero_optimization": {
        "stage": 3,
        # Offload the model parameters If you have an nvme drive - you should use the nvme option.
        # Otherwise, use 'cpu' and remove the `nvme_path` line
        "offload_param": {
            "device": "nvme",
            "nvme_path": "/path/to/nvme/folder",
            "buffer_count": 5,
            "buffer_size": 1e9,
            "max_in_cpu": 1e9
        },
        # Offload the optimizer of choice. If you have an nvme drive - you should use the nvme option.
        # Otherwise, use 'cpu' and remove the `nvme_path` line
        "offload_optimizer": {
            "device": "nvme", # options are 'none', 'cpu', 'nvme'
            "nvme_path": "/path/to/nvme/folder",
            "buffer_count": 4,
            "pin_memory": False,
            "fast_init": False
        },
    },
    "activation_checkpointing": {
        "partition_activations": True,
        "cpu_checkpointing": True,
        "contiguous_memory_optimization": True,
        "number_checkpoints": None,
        "synchronize_checkpoint_boundary": True,
        "profile": False
    },
    # Override pytorch's Adam optim with `FusedAdam` (just called Adam here). Can 
    "optimizer": {
        "type": "Adam",  # You can also use AdamW here
        "params": {
            "lr": LEARNING_RATE,
        },
    },
    'train_batch_size': BATCH_SIZE,
    'gradient_clipping': GRAD_CLIP_NORM,
    'fp16': {
        'enabled': args.fp16,
    },
}
```