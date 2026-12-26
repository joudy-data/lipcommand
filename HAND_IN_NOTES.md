# Project 05 LipCommand: hand-in notes (draft, fill in your own results)

## 1. Tests (paste the last lines from your laptop)
Run from starter/:  uv run python -m pytest tests

Expected before recording:  31 passed, 1 skipped
Expected after Step 5:      32 passed

## 2. My measurement (paste the full output of: uv run python evaluate.py)
[paste here]

What it tells me (2 or 3 sentences, write your own):
- My later takes were recognised [__]% of the time, against a chance level of [__]%.
- The words most often confused were [__] and [__], which look similar on the lips because [__].
- [__] takes may have been cut; [record with --seconds 2.0 / more light / words that look more different].

## 3. The page
[screenshot of http://127.0.0.1:8000/ recognising one of my words]

## 4. Step 6: break it on purpose
| Change | Tests failed | Which |
|---|---|---|
| Delete `PRAGMA foreign_keys = ON` in db.connect | 2 | test_database_cascade_and_unique_name, test_deleting_a_command_deletes_its_samples |
| Remove `exclude_unset=True` in the update_command route | 3 | test_patch_changes_only_the_fields_sent, test_a_new_empty_command_blocks_training_until_disabled, test_a_disabled_command_is_left_out_of_training |
| Remove `scope="function"` from DbDep | 1 | test_the_commit_happens_before_the_response_is_sent |

(Check these on your own laptop: run each change, note the result, undo it.)

## 5. Three short answers (rewrite in your own words)
1. Why divide the lip points by the distance between the eyes?
   A face close to the camera is bigger in pixels than the same face far away. Measured in eye distances,
   the same mouth movement gives the same numbers near or far, so the model learns the shape, not the size.

2. Why does evaluate.py test on later takes instead of a random split?
   The service is used like that: train today, speak tomorrow. Later takes can differ in light, position and
   tiredness. A random split mixes takes recorded seconds apart, so it would measure an easier problem and
   report a number that is too good.

3. What would go wrong without exclude_unset=True?
   model_dump() would also return the fields the client did not send, as None. A PATCH with only
   {"enabled": false} would then also send name = None, so disabling a command would be refused or would
   wipe its name. With exclude_unset=True, only the fields the client really sent are changed.
