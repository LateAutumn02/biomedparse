import torch

from src.model.reference_prompt import ReferencePromptEncoder


def test_reference_prompt_shapes_and_gradients():
    module = ReferencePromptEncoder(
        hidden_dim=64,
        encoder_width=16,
        token_grid_size=2,
        nheads=4,
    )
    text = torch.randn(7, 2, 64)
    image = torch.randint(0, 256, (2, 1, 96, 80), dtype=torch.uint8)
    mask = torch.zeros(2, 1, 96, 80)
    mask[:, :, 20:70, 15:60] = 1

    fused, reference = module(text, image, mask)
    assert fused.shape == text.shape
    assert reference.shape == (5, 2, 64)

    fused.square().mean().backward()
    assert any(
        parameter.grad is not None
        for parameter in module.parameters()
        if parameter.requires_grad
    )


def test_reference_batch_broadcast():
    module = ReferencePromptEncoder(
        hidden_dim=32,
        encoder_width=8,
        token_grid_size=2,
        nheads=4,
    )
    text = torch.randn(5, 3, 32)
    image = torch.rand(1, 3, 64, 64)
    mask = torch.ones(1, 64, 64)

    fused, reference = module(text, image, mask)
    assert fused.shape == (5, 3, 32)
    assert reference.shape == (5, 3, 32)
