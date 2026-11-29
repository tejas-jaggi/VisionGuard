# Category lists

Each file `<category_list_id>.csv` is one versioned category list (format: `contracts/category_list.json`).

- The file name is the list ID. A list file never changes once it has been used; a changed list gets a new file and a new ID.
- Row order defines the classifier's `logits` column order.
- Columns: `class_name` (exact GroceryStoreDataset fine-class name) and `gsd_class_id` (its ID in the dataset's `classes.csv`).

| File | Status |
|---|---|
| `K37-draft.csv` | **Draft, provisional.** The 37 candidate produce categories in their documented order. The final known list (expected to be about 25 categories) has not been chosen; it will be a new file with a new ID. |
