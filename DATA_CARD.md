# Data card: VisionGuard team photo test set

This card describes the photos the VisionGuard team collected to evaluate its models. **The photos themselves are
restricted and are not in this repository.** The code, configurations and category lists in this repository are public.

## Summary

| | |
|---|---|
| Purpose | Final evaluation of a grocery classifier and its reliability (accept-or-review) scores on real photos taken by the team. Not used to train any model |
| Collected by | The three team members, for CS 441 (Fall 2026) at UIUC |
| Collection dates | December 8 and December 12, 2026 |
| Where | Grocery items: inside the same local supermarket in both sessions, with the store's permission. Three non-food objects: at home |
| Size | 45 physical items, 90 model photos (2 per item) |
| Format | JPEG photos from two phone cameras, plus a private CSV photo list with labels and SHA-256 fingerprints |
| Category list | `K22-v1`: 22 grocery categories taken from the GroceryStoreDataset (`configs/categories/K22-v1.csv`) |
| Access | Restricted (see "Access" below) |

## What one example is

- A **physical item** is one distinct retail unit, such as one lemon. A sealed pack (for example a box of strawberries)
  counts as one item and is never split.
- Each item has exactly **two model photos**:
  - **HND:** the item held in one hand;
  - **BAG:** the same item inside a clear produce bag, at least half visible.
- Most items also have one **ID photo** that records the evidence for the label (usually the shelf price tag). ID photos
  are never shown to the model.

## Groups and splits

| Group | Split | Items | Model photos | Notes |
|---|---|---|---|---|
| Known, development | `team_dev` | 5 | 10 | Used only to choose accept thresholds |
| Known, final | `team_final` | 18 | 36 | Final test. 15 categories; three categories have 2 items |
| Grocery-unfamiliar | `team_final` | 19 | 38 | Produce outside the 22 categories, one item per type |
| Out-of-domain | `team_final` | 3 | 6 | A shoe, a mug and a phone charger |
| **Total** | | **45** | **90** | |

- **Known categories covered:** 19 of 22. Development: Granny Smith, Cantaloupe, Honeydew Melon, Green Bell Pepper,
  Orange Bell Pepper. Final: Avocado (2 items), Cucumber, Garlic, Ginger, Granny Smith, Lemon (2), Lime, Mango, Pineapple,
  Pomegranate, Red Bell Pepper, Red Delicious, Yellow Bell Pepper, Yellow Onion (2), Zucchini. Golden Delicious, Kiwi and
  Orange have no item.
- **Grocery-unfamiliar types (19):** acorn squash, artichoke, blueberries, broccoli, butternut squash, cauliflower,
  chayote, cilantro, sweet corn, dragon fruit, grapes, kale, lettuce, parsnip, radish, rutabaga, spaghetti squash,
  strawberries and turnip. Each type was checked against the GroceryStoreDataset class list so that it is not one of
  our known categories.
- **How the split was made:** before collection, a seeded random draw gave a development or final role to each planned
  item slot in every known category. Each collected item took the role of its slot. No item appears in both splits.
  All unfamiliar and out-of-domain items are in the final split.

## Labels and verification

- Every item's label has recorded evidence:
  - 40 items: a shelf tag or product sticker, photographed in the item's ID photo;
  - 1 item (a Red Delicious apple): no ID photo; its price sticker is visible in its bag photo;
  - 1 item (a chayote): no shelf tag or product label; a store employee identified it; no ID photo;
  - 3 out-of-domain objects: identified by the objects themselves.
- Every model photo was label-checked by a team member other than the one who took it.
- Automatic checks: each model photo is a fully decodable JPEG with no GPS data, matches its recorded SHA-256
  fingerprint, and belongs to exactly one split.

## Collection process and curation

- 155 photo records (model and ID photos) were captured; 133 passed the checks. The 22 rejected photos are kept on
  record with a reason (for example an apple sold as an Opal, not a Golden Delicious, and first attempts where the
  item was barely inside the bag).
- Six unfamiliar items from the first session had no hand photo; new units of the same six types were photographed in
  the second session, and the old records were kept and marked unusable.

## Known limitations and deviations

- **Smaller than planned.** The plan was 22 development and 66 final known items; 5 development and 18 final were
  collected. This reduction was accepted after collection, not planned in advance.
- **Category gaps.** Golden Delicious, Kiwi and Orange are missing; four categories appear only in development.
- **Unfamiliar types.** 20 types were planned, plus 3 approved spares. 17 planned types were collected; celery, jicama
  and coconut were not. Two spares (blueberries, dragon fruit) were used, giving 19 types.
- **ID photos.** Store ID photos show shelf tags or stickers rather than the printed ID cards first planned. The ID
  photos of the three out-of-domain objects show the ID card on a screen.
- **One unclear photo.** One turnip "hand" photo does not show the hand; it was accepted with a note.
- **Narrow conditions.** Supermarket photos from two sessions, two phones and two photo conditions. Results may not carry over to other
  stores, cameras, lighting or backgrounds.
- **Small sample.** With 18 final known items, statistics computed on this set have wide uncertainty.

## Privacy

- The team confirmed that the 90 model photos show no faces or screens.
- All 90 model photo files were checked for EXIF GPS tags and XMP/IPTC location fields; none was found. The 64 photos
  from the first session carry no EXIF metadata at all; the 26 from the second session keep camera and time metadata
  but no location fields.
- This check covers only the 90 model photos. Some original camera files from the first session contain GPS location
  data, and the original, ID, rejected and earlier intake copies were not all audited. None of them is shared.
- The model photos show team members' hands and were taken inside a store.
- Collection records identify collectors by initials only and are not public.

## Access

The photos, the photo list and the item-level collection records are **not publicly distributed**, and there is no
public request process. Access is limited to the team; CS 441 course staff who need to inspect the data can contact
the team members named in the report.

## Related public data

The classifier was trained on the public GroceryStoreDataset (M. Klasson, C. Zhang, H. Kjellström, WACV 2019),
<https://github.com/marcusklasson/GroceryStoreDataset>. This repository does not redistribute its images.
