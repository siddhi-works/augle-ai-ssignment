"""The teacher's main loss may only see the normal queries. In training RT-DETR
adds denoising queries, which start next to the true boxes; transformers 5.5.0
leaves them in the last layer's loss, where they take the normal queries' matches."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from teacher import loss_in_full_precision  # noqa: E402

NORMAL = 20


def tiny_teacher(num_denoising):
    """A small RT-DETR with random weights, two decoder layers and 20 normal queries."""
    from transformers import RTDetrConfig, RTDetrForObjectDetection
    from transformers.models.rt_detr import RTDetrResNetConfig
    torch.manual_seed(0)
    backbone = RTDetrResNetConfig(embedding_size=16, hidden_sizes=[16, 32, 64, 128], depths=[1, 1, 1, 1], layer_type="basic",
                                  out_features=["stage2", "stage3", "stage4"])
    return RTDetrForObjectDetection(RTDetrConfig(
        num_labels=3, backbone_config=backbone, encoder_in_channels=[32, 64, 128], d_model=32, encoder_hidden_dim=32,
        decoder_in_channels=[32, 32, 32], decoder_layers=2, encoder_ffn_dim=32, decoder_ffn_dim=32, num_queries=NORMAL,
        num_denoising=num_denoising, decoder_attention_heads=2, encoder_attention_heads=2)).train()


def forward(model):
    """The same two photos (two objects and one object) and the same denoising noise every time."""
    labels = [{"class_labels": torch.tensor([1, 0]), "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.2], [0.3, 0.6, 0.3, 0.5]])},
              {"class_labels": torch.tensor([2]), "boxes": torch.tensor([[0.4, 0.4, 0.3, 0.3]])}]
    pixels = torch.rand(2, 3, 128, 128, generator=torch.Generator().manual_seed(1))
    torch.manual_seed(2)
    return model(pixel_values=pixels, labels=labels)


def main_terms(losses):
    return {k: v for k, v in losses.items() if "_aux_" not in k and "_dn_" not in k}


def test_a_good_normal_query_is_not_taught_to_be_background():
    from transformers import RTDetrConfig
    from transformers.loss.loss_rt_detr import RTDetrForObjectDetectionLoss
    denoising, good = 12, 15  # 12 denoising queries, then 20 normal ones
    true_box = torch.tensor([0.5, 0.5, 0.4, 0.4])
    logits = torch.full((1, 2, denoising + NORMAL, 3), -4.0)
    boxes = torch.tensor([0.1, 0.1, 0.1, 0.1]).repeat(1, 2, denoising + NORMAL, 1)
    logits[:, :, 0, 1], boxes[:, :, 0] = 4.0, true_box  # a denoising query exactly on the object
    logits[:, :, good, 1], boxes[:, :, good] = 0.0, torch.tensor([0.505, 0.5, 0.4, 0.4])  # a normal one almost on it
    logits.requires_grad_()
    meta = {"dn_positive_idx": (torch.arange(0, denoising, 2),), "dn_num_group": 6, "dn_num_split": [denoising, NORMAL]}
    model = SimpleNamespace(loss_function=RTDetrForObjectDetectionLoss)
    loss_in_full_precision(model, "cpu")
    loss, _, _ = model.loss_function(
        logits[:, -1], [{"class_labels": torch.tensor([1]), "boxes": true_box[None]}], torch.device("cpu"), boxes[:, -1],
        RTDetrConfig(num_labels=3, num_queries=NORMAL), logits, boxes, enc_topk_logits=logits[:, 0, denoising:].detach(),
        enc_topk_bboxes=boxes[:, 0, denoising:], denoising_meta_values=meta)
    loss.backward()
    assert logits.grad[0, -1, good, 1] < 0  # a negative gradient raises the score


def test_only_the_main_loss_changes_and_it_sees_the_normal_queries(monkeypatch):
    from transformers.loss.loss_rt_detr import RTDetrHungarianMatcher
    plain = forward(tiny_teacher(num_denoising=10)).loss_dict
    seen, match = [], RTDetrHungarianMatcher.forward

    def counting(self, outputs, targets):
        seen.append(outputs["logits"].shape[1])
        return match(self, outputs, targets)
    monkeypatch.setattr(RTDetrHungarianMatcher, "forward", counting)
    model = tiny_teacher(num_denoising=10)
    loss_in_full_precision(model, "cpu")
    out = forward(model)
    assert out.logits.shape[1] > NORMAL  # the denoising queries were really there
    assert seen == [NORMAL] * 3  # last layer, first layer, encoder
    assert set(out.loss_dict) == set(plain) and any("_dn_" in k for k in plain) and any("_aux_" in k for k in plain)
    for name in set(plain) - set(main_terms(plain)):  # auxiliary and denoising terms: untouched
        assert torch.allclose(out.loss_dict[name], plain[name]), name
    assert torch.isfinite(out.loss)
    out.loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_without_denoising_the_loss_is_the_library_loss():
    plain = forward(tiny_teacher(num_denoising=0))
    model = tiny_teacher(num_denoising=0)
    loss_in_full_precision(model, "cpu")
    out = forward(model)
    assert out.logits.shape[1] == NORMAL and not any("_dn_" in k for k in out.loss_dict)
    assert torch.allclose(out.loss, plain.loss)
    out.loss.backward()


def test_a_query_count_that_does_not_add_up_stops_the_training():
    model = SimpleNamespace(loss_function=lambda *args, **kwargs: None)
    loss_in_full_precision(model, "cpu")
    already_split = torch.zeros(1, NORMAL, 3)
    with pytest.raises(ValueError, match="queries"):
        model.loss_function(already_split, [], "cpu", torch.zeros(1, NORMAL, 4), SimpleNamespace(num_queries=NORMAL),
                            denoising_meta_values={"dn_num_split": [12, NORMAL]})


def tiny_dfine():
    """A small D-FINE with random weights, two decoder layers and 20 normal queries."""
    from transformers import DFineConfig, DFineForObjectDetection, HGNetV2Config
    torch.manual_seed(0)
    backbone = HGNetV2Config(
        stem_channels=[3, 8, 16], hidden_sizes=[16, 32, 32, 32], embedding_size=16, depths=[1, 1, 1, 1],
        stage_in_channels=[16, 32, 32, 32], stage_mid_channels=[8, 8, 8, 8], stage_out_channels=[32, 32, 32, 32],
        stage_num_blocks=[1, 1, 1, 1], stage_downsample=[False, True, True, True], stage_light_block=[False] * 4,
        stage_kernel_size=[3, 3, 3, 3], stage_numb_of_layers=[1, 1, 1, 1], out_features=["stage2", "stage3", "stage4"])
    return DFineForObjectDetection(DFineConfig(
        num_labels=3, backbone_config=backbone, encoder_in_channels=[32, 32, 32], encoder_hidden_dim=32, d_model=32,
        decoder_in_channels=[32, 32, 32], decoder_layers=2, encoder_ffn_dim=32, decoder_ffn_dim=32, num_queries=NORMAL,
        num_denoising=10, decoder_attention_heads=2, encoder_attention_heads=2, hidden_expansion=1.0)).train()


def test_dfine_main_loss_sees_only_the_normal_queries(monkeypatch):
    from transformers.loss.loss_rt_detr import RTDetrHungarianMatcher
    plain = forward(tiny_dfine()).loss_dict
    seen, match = [], RTDetrHungarianMatcher.forward

    def counting(self, outputs, targets):
        seen.append(outputs["logits"].shape[1])
        return match(self, outputs, targets)
    monkeypatch.setattr(RTDetrHungarianMatcher, "forward", counting)
    model = tiny_dfine()
    loss_in_full_precision(model, "cpu")
    out = forward(model)
    assert out.logits.shape[1] > NORMAL and seen and set(seen) == {NORMAL}
    for name in set(plain) - set(main_terms(plain)):
        assert torch.allclose(out.loss_dict[name], plain[name]), name
    out.loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_dfine_is_the_same_after_saving(tmp_path):
    from teacher import load_model
    model = tiny_dfine().eval()
    model.save_pretrained(tmp_path)
    again = load_model(tmp_path).eval()
    pixels = torch.rand(1, 3, 128, 128, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        one, two = model(pixel_values=pixels), again(pixel_values=pixels)
    assert torch.allclose(one.logits, two.logits) and torch.allclose(one.pred_boxes, two.pred_boxes)


def with_known(model, known):
    """forward(), but the second photo says which of its classes were labelled."""
    original = model.loss_function

    def loss(logits, labels, *args, **kwargs):
        labels = [dict(labels[0], known=torch.ones(3, dtype=torch.bool)), dict(labels[1], known=torch.tensor(known))]
        return original(logits, labels, *args, **kwargs)
    model.loss_function = loss
    return forward(model)


@pytest.mark.parametrize("make", [lambda: tiny_teacher(num_denoising=10), tiny_dfine])
def test_a_class_that_was_not_labelled_teaches_nothing(make):
    def class_gradient(known):
        model = make()
        loss_in_full_precision(model, "cpu")
        out = with_known(model, known)
        out.logits.retain_grad(), out.intermediate_logits.retain_grad(), out.enc_topk_logits.retain_grad()
        out.loss.backward()
        return [g.grad for g in (out.intermediate_logits, out.enc_topk_logits)]
    for all_known, hidden in zip(class_gradient([True] * 3), class_gradient([False, True, True])):
        assert all_known[1][..., 0].abs().sum() > 0  # normally the empty class is pushed down
        assert hidden[1][..., 0].abs().sum() == 0  # not labelled: left alone
        assert hidden[1][..., 1:].abs().sum() > 0 and hidden[0][..., 0].abs().sum() > 0  # everything else still learns


def test_training_ends_in_time():
    from teacher import epochs_that_fit
    assert epochs_that_fit(1.0, 300, 26) == 11  # 12 would leave nothing for a slower epoch
    assert epochs_that_fit(3.0, 200, 26) == 26 and epochs_that_fit(0.01, 300, 26) == 1
