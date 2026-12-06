CREATE TABLE posts (
    id INTEGER PRIMARY KEY,
    author TEXT NOT NULL,
    title TEXT NOT NULL,
    created TEXT NOT NULL DEFAULT (datetime('now'))
);
