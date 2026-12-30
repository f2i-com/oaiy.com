-- Runs once, when the app is first opened.
CREATE TABLE customers (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  name TEXT NOT NULL UNIQUE
);

CREATE TABLE jobs (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  customer_id INTEGER NOT NULL REFERENCES customers (id),
  item TEXT NOT NULL,
  price REAL NOT NULL,
  status TEXT NOT NULL DEFAULT 'waiting' CHECK (status IN ('waiting', 'working', 'done')),
  created_at TEXT NOT NULL
);

INSERT INTO customers (name) VALUES ('Ana Lopez'), ('Sam Reed');
INSERT INTO jobs (customer_id, item, price, status, created_at) VALUES
  (1, 'Road bike: new chain', 45.5, 'working', '2026-11-30T09:30:00Z'),
  (2, 'Kettle: leaks at the base', 20, 'waiting', '2026-12-02T14:10:00Z');
