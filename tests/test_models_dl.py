from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from freight_ml.models_dl import (
    CategoricalEncoder,
    DLConfig,
    FTTransformerLite,
    TabularResNet,
    decode_target,
    encode_target,
    get_device,
    group_feature_indices,
    train_multiseed_fold,
)


def _make_tiny_df(n: int = 120, unseen: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    cities = ["Atlanta", "Dallas", "Denver"] if not unseen else ["UnseenCityA", "UnseenCityB"]
    dates = pd.date_range("2025-01-01", periods=n, freq="D")
    dist = rng.uniform(150.0, 900.0, size=n)
    pickup = rng.choice(cities, size=n)
    delivery = rng.choice(cities, size=n)
    equip = rng.choice(["Dry Van", "Reefer", "Flatbed"], size=n)
    weight = rng.uniform(15_000.0, 42_000.0, size=n)
    # Include a couple negative weights
    if n >= 10:
        weight[3] = -25_000.0
    rate = dist * 2.1 + 150.0 + rng.normal(0.0, 30.0, size=n)
    return pd.DataFrame(
        {
            "load_id": [f"L{i}" for i in range(n)],
            "pickup": pickup,
            "delivery": delivery,
            "pickup_lat": rng.uniform(30.0, 42.0, size=n),
            "pickup_lon": rng.uniform(-105.0, -80.0, size=n),
            "delivery_lat": rng.uniform(30.0, 42.0, size=n),
            "delivery_lon": rng.uniform(-105.0, -80.0, size=n),
            "distance": dist,
            "equipment": equip,
            "weight": weight,
            "date": dates,
            "market_index": rng.uniform(0.9, 1.15, size=n),
            "quote_signal": rng.uniform(1.8, 2.3, size=n),
            "posted_rate": np.clip(rate, 50.0, None),
        }
    )


def test_categorical_encoder_unk_handling() -> None:
    df_tr = pd.DataFrame(
        {
            "pickup": ["Atlanta", "Dallas"],
            "delivery": ["Denver", "Atlanta"],
            "equipment": ["Dry Van", "Reefer"],
        }
    )
    df_ev = pd.DataFrame(
        {
            "pickup": ["Atlanta", "UnseenCity"],
            "delivery": ["UnseenCity", "Denver"],
            "equipment": ["Flatbed", "Dry Van"],
        }
    )
    enc = CategoricalEncoder().fit(df_tr)
    arr_tr = enc.transform(df_tr)
    arr_ev = enc.transform(df_ev)

    assert (arr_tr >= 1).all()
    assert arr_ev[0, 0] >= 1
    assert arr_ev[1, 0] == 0  # unseen pickup -> <UNK>
    assert arr_ev[0, 1] == 0  # unseen delivery -> <UNK>
    assert arr_ev[0, 2] == 0  # unseen equipment -> <UNK>


@pytest.mark.parametrize("target_mode", ["log1p", "rpm"])
def test_target_encode_decode_roundtrip(target_mode: str) -> None:
    y = np.array([150.0, 1250.5, 4200.0])
    dist = np.array([100.0, 500.0, 1500.0])
    encoded = encode_target(y, dist, target_mode)
    decoded = decode_target(encoded, dist, target_mode)
    np.testing.assert_allclose(decoded, y, rtol=1e-6, atol=1e-6)


def test_group_feature_indices_covers_all_columns() -> None:
    names = [
        "distance",
        "haversine_miles",
        "pickup_lat",
        "bearing_sin",
        "cluster_id",
        "weight_abs",
        "equip_Dry Van",
        "dow_sin",
        "days_to_christmas",
        "market_index",
        "te_lane_rpm",
        "knn_lane_rpm",
        "mystery_feature",
    ]
    groups = group_feature_indices(names)
    flat = [idx for g in groups for idx in g]
    assert sorted(flat) == list(range(len(names)))


@pytest.mark.parametrize("arch", ["resnet", "ft_transformer"])
def test_architectures_forward_backward_with_unk(arch: str) -> None:
    dev = get_device()
    n_num = 16
    cards = [10, 10, 4]
    if arch == "resnet":
        model: torch.nn.Module = TabularResNet(n_num, cards, d_hidden=32, n_blocks=2, n_freqs=4)
    else:
        groups = [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]]
        model = FTTransformerLite(groups, cards, d_token=16, n_layers=2, n_heads=4)
    model = model.to(dev)
    x_num = torch.randn(12, n_num, device=dev)
    x_cat = torch.zeros(12, 3, dtype=torch.long, device=dev)  # all <UNK>
    y = torch.randn(12, device=dev)

    out = model(x_num, x_cat)
    assert out.shape == (12,)
    assert torch.isfinite(out).all()
    loss = torch.nn.functional.mse_loss(out, y)
    loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())


def test_train_multiseed_fold_unseen_cities_and_reduced_mode() -> None:
    tr = _make_tiny_df(120, unseen=False)
    ev_unseen = _make_tiny_df(20, unseen=True)
    y_tr = tr["posted_rate"].to_numpy(dtype=np.float64)

    for mode, arch in [("full", "resnet"), ("reduced", "resnet"), ("full", "ft_transformer")]:
        cfg = DLConfig(
            arch=arch,
            feature_mode=mode,
            epochs=2,
            patience=2,
            batch_size=32,
            d_hidden=32,
            n_blocks=1,
            d_token=16,
            n_layers=1,
            n_heads=2,
        )
        reduced_drop = [
            "market_index",
            "quote_signal",
            "pickup_lat",
            "pickup_lon",
            "delivery_lat",
            "delivery_lon",
        ]
        ev_df = ev_unseen.drop(columns=reduced_drop) if mode == "reduced" else ev_unseen
        (preds,), infos = train_multiseed_fold(
            tr, y_tr, [ev_df], cfg, seeds=(42, 43)
        )
        assert preds.shape == (len(ev_df),)
        assert np.all(np.isfinite(preds))
        assert np.all(preds > 0.0)
        assert len(infos) == 2
