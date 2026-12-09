import sqlite3

import pandas as pd

src = sqlite3.connect("olist.db")
dst = sqlite3.connect("olist_sample.db")


def load(name):
    return pd.read_sql_query(f"SELECT * FROM {name}", src)


orders = pd.read_sql_query("SELECT * FROM orders ORDER BY RANDOM() LIMIT 8000", src)
order_ids = set(orders.order_id)

items = load("order_items")
items = items[items.order_id.isin(order_ids)]
payments = load("order_payments")
payments = payments[payments.order_id.isin(order_ids)]
reviews = load("order_reviews")
reviews = reviews[reviews.order_id.isin(order_ids)]
customers = load("customers")
customers = customers[customers.customer_id.isin(set(orders.customer_id))]
products = load("products")
products = products[products.product_id.isin(set(items.product_id))]
sellers = load("sellers")
sellers = sellers[sellers.seller_id.isin(set(items.seller_id))]

tables = {
    "orders": orders,
    "order_items": items,
    "order_payments": payments,
    "order_reviews": reviews,
    "customers": customers,
    "products": products,
    "sellers": sellers,
    "product_category_name_translation": load("product_category_name_translation"),
}

for name, df in tables.items():
    df.to_sql(name, dst, if_exists="replace", index=False)
    print(f"{name}: {len(df)} rows")

dst.close()