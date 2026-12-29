"""Generic retail catalogue used by the synthetic data generator.

Every store and product here is invented for demonstration. Prices are in
Pakistani rupees and sized to be plausible for everyday grocery items, but
they are not taken from any real shop.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Store:
    store_id: str
    name: str
    city: str
    demand_multiplier: float


@dataclass(frozen=True)
class Product:
    sku: str
    name: str
    category: str
    base_daily_units: float
    base_price_rs: float
    price_elasticity: float
    promo_lift: float
    pack_size: int
    seasonal_amplitude: float
    seasonal_peak_month: int


STORES: tuple[Store, ...] = (
    Store("ST-LHR-01", "Northgate General Store", "Lahore", 1.25),
    Store("ST-KHI-01", "Harbour Mart", "Karachi", 1.10),
    Store("ST-ISB-01", "Capital Corner Store", "Islamabad", 0.85),
    Store("ST-FSD-01", "Canal Road Traders", "Faisalabad", 0.95),
)

PRODUCTS: tuple[Product, ...] = (
    Product("SKU-RICE-5KG", "Basmati Rice 5kg", "Staples", 14.0, 1850.0, -0.9, 0.35, 5, 0.10, 3),
    Product("SKU-OIL-1L", "Cooking Oil 1L", "Staples", 22.0, 560.0, -1.1, 0.45, 12, 0.08, 3),
    Product("SKU-TEA-250G", "Black Tea 250g", "Beverages", 11.0, 420.0, -0.7, 0.30, 12, 0.22, 12),
    Product("SKU-MILK-1L", "Fresh Milk 1L", "Dairy", 38.0, 220.0, -0.5, 0.15, 12, 0.12, 6),
    Product("SKU-EGGS-12", "Eggs (dozen)", "Dairy", 17.0, 340.0, -0.6, 0.20, 10, 0.18, 12),
    Product("SKU-DET-1KG", "Laundry Detergent 1kg", "Household", 8.0, 650.0, -1.0, 0.50, 6, 0.06, 4),
    Product("SKU-SHAM-350", "Shampoo 350ml", "Personal Care", 6.5, 480.0, -1.2, 0.55, 12, 0.09, 7),
    Product("SKU-BISC-800", "Tea Biscuits 800g", "Snacks", 13.0, 300.0, -0.8, 0.40, 24, 0.15, 12),
)


def product_by_sku(sku: str) -> Product | None:
    """Return the catalogue product for a SKU, or None for unknown SKUs."""
    for product in PRODUCTS:
        if product.sku == sku:
            return product
    return None


def pack_size_for(sku: str) -> int:
    """Supplier pack size for a SKU; unknown (user-supplied) SKUs default to 1."""
    product = product_by_sku(sku)
    return product.pack_size if product is not None else 1
