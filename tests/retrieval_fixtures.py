"""A tiny, hand-built catalogue and configuration for retrieval tests (no real data)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from src.utils.config import AppConfig

PRODUCT_COLUMNS = [
    "product_id",
    "product_locale",
    "product_title",
    "product_description",
    "product_bullet_point",
    "product_brand",
    "brand_normalized",
    "brand_is_placeholder",
    "product_color",
    "searchable_text",
    "referenced_in_examples",
]

# (id, locale, title, description, bullets, brand, brand_key, placeholder, colour)
PRODUCTS = [
    (
        "U1",
        "us",
        "Sony WH-1000XM4 Wireless Noise Cancelling Headphones",
        "Industry leading noise",
        "30 hour battery",
        "Sony",
        "sony",
        False,
        "Black",
    ),
    (
        "U2",
        "us",
        "Clear Case for Apple iPhone 16 Pro",
        None,
        "Shockproof",
        "Generic",
        None,
        True,
        None,
    ),
    ("U3", "us", "Portable Bluetooth Speaker Waterproof", None, None, "JBL", "jbl", False, "Blue"),
    (
        "U4",
        "us",
        "USB C Cable 6ft Fast Charging",
        None,
        "Nylon braided",
        "Anker",
        "anker",
        False,
        None,
    ),
    ("U5", "us", "RTX4070 Graphics Card 12GB", None, None, "NVIDIA", "nvidia", False, None),
    (
        "U6",
        "us",
        "Samsung Galaxy S25 Ultra Phone Case",
        None,
        "Slim fit",
        "OtterBox",
        "otterbox",
        False,
        None,
    ),
    ("U7", "us", "Wireless Mouse", None, None, "Logitech", "logitech", False, "Gray"),
    ("U1", "us", "DUPLICATE ROW MUST BE SKIPPED", None, None, "Sony", "sony", False, None),
    (
        "E1",
        "es",
        "Zapatillas Nike Running Hombre",
        None,
        "Suela de goma",
        "Nike",
        "nike",
        False,
        "Negro",
    ),
    ("E2", "es", "Funda iPhone 12 silicona", None, None, "Desconocido", None, True, None),
    (
        "U1",
        "es",
        "Sony WH-1000XM4 Auriculares Inalámbricos",
        None,
        None,
        "Sony",
        "sony",
        False,
        None,
    ),
    (
        "J1",
        "jp",
        "ソニー ワイヤレスヘッドホン WH-1000XM4",
        None,
        None,
        "ソニー(SONY)",
        "ソニー(sony)",
        False,
        None,
    ),
    ("J2", "jp", "iPhone用 ケース 透明", None, None, "ノーブランド品", None, True, None),
    ("J3", "jp", None, None, "テスト 商品", None, None, False, None),
]


def write_catalogue(path: Path, rows: list[tuple] | None = None) -> Path:
    """Write a products Parquet file with the processed-catalogue schema."""
    rows = PRODUCTS if rows is None else rows
    columns: dict[str, list] = {c: [] for c in PRODUCT_COLUMNS}
    for pid, loc, title, desc, bullets, brand, key, placeholder, colour in rows:
        values = {
            "product_id": pid,
            "product_locale": loc,
            "product_title": title,
            "product_description": desc,
            "product_bullet_point": bullets,
            "product_brand": brand,
            "brand_normalized": key,
            "brand_is_placeholder": placeholder,
            "product_color": colour,
            "searchable_text": title,
            "referenced_in_examples": True,
        }
        for name in PRODUCT_COLUMNS:
            columns[name].append(values[name])
    schema = pa.schema(
        [
            (
                c,
                pa.bool_()
                if c in {"brand_is_placeholder", "referenced_in_examples"}
                else pa.string(),
            )
            for c in PRODUCT_COLUMNS
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(columns, schema=schema), path, row_group_size=5)
    return path


def retrieval_config(config: AppConfig, tmp_path: Path, **retrieval_changes) -> AppConfig:
    """``config`` pointed at the tiny catalogue and a temporary index directory."""
    products = tmp_path / "processed" / "products.parquet"
    if not products.exists():
        write_catalogue(products)
    outputs = replace(config.data.outputs, esci_products=products)
    retrieval = replace(
        config.retrieval,
        index=replace(config.retrieval.index, dir=tmp_path / "bm25", build_batch_size=3),
        **retrieval_changes,
    )
    return replace(config, data=replace(config.data, outputs=outputs), retrieval=retrieval)
