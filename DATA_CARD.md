# Data card: VisionGuard team photo test set

This card describes the photos the VisionGuard team collected to evaluate its models. **The team-collected images and
the item-level records that describe them are not publicly distributed and are not in this repository.** The code,
configurations and category lists in this repository are public.

## Purpose

The set is used only for evaluation: to measure how well a grocery classifier and its reliability (accept-or-review)
scores work on real photos taken by the team, outside the public dataset the classifier was trained on. No model was
trained on these photos.

## Summary

| | |
|---|---|
| Collected by | The three team members, for CS 441 (Fall 2026) |
| Setting | Grocery items and a small number of non-food objects, photographed by the team |
| Size | 45 physical items, 90 model photos (2 per item) |
| Format | JPEG phone photos, with a restricted photo list that records labels and SHA-256 fingerprints |
| Category list | `K22-v1`: 22 grocery categories taken from the GroceryStoreDataset (`configs/categories/K22-v1.csv`) |
| Access | Restricted (see "Privacy and access" below) |

## What one example is

- A **physical item** is one distinct retail unit, such as one lemon. A sealed pack (for example a box of strawberries)
  counts as one item and is never split.
- Each item has exactly **two model photos**:
  - **HND:** the item held in one hand;
  - **BAG:** the same item inside a clear produce bag, at least half visible.
- Separate label-evidence photos (usually of a shelf price tag) are kept for most items. They are never shown to the
  model.

## Groups and splits

| Group | Split | Items | Model photos | Use |
|---|---|---|---|---|
| Known, development | development | 5 | 10 | Used only to choose accept thresholds |
| Known, final | final | 18 | 36 | Final test. 15 categories; three categories have 2 items |
| Grocery-unfamiliar | final | 19 | 38 | Final test. Produce outside the 22 categories, one item per type |
| Out-of-domain | final | 3 | 6 | Final test. Non-food objects |
| **Total** | | **45** | **90** | |

- **Known** items belong to one of the 22 categories. **Grocery-unfamiliar** items are produce that is not in the
  category list (for example broccoli, kale and strawberries); each type was checked against the GroceryStoreDataset
  class list. **Out-of-domain** items are not food. For unfamiliar and out-of-domain items, every prediction is wrong
  by definition, because the classifier always outputs one of its 22 categories.
- **Known categories covered:** 19 of 22 overall; 15 in the final split, 4 only in development. Golden Delicious,
  Kiwi and Orange have no item.
- **How the split was made:** before collection, a seeded random draw gave a development or final role to each planned
  item slot in every known category. Each collected item took the role of its slot, and no role was changed after
  photos or results were seen. No physical item appears in both splits. All unfamiliar and out-of-domain items are in
  the final split.

## Collection and annotation

- Photos were taken by the team in two collection sessions, under fixed condition rules (hand and bag, one item per
  photo).
- **Labels.** Every item's label has recorded evidence. For most items this is a shelf tag or product sticker in a
  label-evidence photo; for a small number of grocery items it is other recorded evidence (for example a sticker visible
  in a model photo); the out-of-domain objects are identified by the objects themselves.
- **Independent check.** Every model photo was label-checked by a team member other than the one who took it.
- **Automatic checks.** Each model photo must be a fully decodable JPEG without GPS metadata, match its recorded SHA-256
  fingerprint, and belong to exactly one split.
- **Curation.** 155 photo records (model and label-evidence photos) were captured and 133 passed the checks. Rejected
  and incomplete records were kept on record with a reason and are not used.

## Limitations

- **Smaller than planned.** The plan was 22 development and 66 final known items; 5 development and 18 final were
  collected. This reduction was accepted after collection, not planned in advance.
- **Category gaps.** Three categories are missing, and four appear only in development, so the final known set covers
  15 of the 22 categories.
- **Unfamiliar types.** 19 types were collected instead of the 20 planned; spare types replaced some planned types
  that could not be collected.
- **Narrow conditions.** Photos come from a small number of sessions, phones, lighting conditions and backgrounds, and
  two photo conditions. Results may not carry over to other locations, cameras or settings.
- **Small sample.** With 18 final known items, statistics computed on this set have wide uncertainty.

## Privacy and access

- The team confirmed that the model photos show no faces or screens. As team-collected photos, they may still contain
  incidental personal details.
- The team-collected images, the photo list and all item-level collection records are **not publicly distributed**.
  Original camera files and other collection photos are never shared.

## Related public data

The classifier was trained on the public GroceryStoreDataset (M. Klasson, C. Zhang, H. Kjellström, *A Hierarchical
Grocery Store Image Dataset with Visual and Semantic Labels*, WACV 2019),
<https://github.com/marcusklasson/GroceryStoreDataset>. This repository does not redistribute its images.
