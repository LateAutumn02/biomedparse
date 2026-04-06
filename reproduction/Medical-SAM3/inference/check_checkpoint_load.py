from sam3_inference import SAM3Model
import torch


def main():
    ckpt = "/media/data2/wujingming/biomedsegfm_challenge/Medical-SAM3_runtime/checkpoints/checkpoint.pt"
    print("torch", torch.__version__, flush=True)
    print("cuda_available", torch.cuda.is_available(), flush=True)
    print("loading_checkpoint", ckpt, flush=True)
    model = SAM3Model(
        device="cuda" if torch.cuda.is_available() else "cpu",
        checkpoint_path=ckpt,
    )
    model.load_model()
    print("load_success", model.model.__class__.__name__, flush=True)


if __name__ == "__main__":
    main()
