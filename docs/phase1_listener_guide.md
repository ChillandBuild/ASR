# Listening task: guide for listeners and the adjudicator

Draft. Use it only after the [pilot protocol](phase1_pilot_protocol.md) is approved. All examples are invented or
taken from the project's public documents.

## Rules for everyone

- Work alone, from the audio. Do not discuss clips with other listeners.
- Do not use speech-to-text or AI tools, search for the clips, or share the recordings. They are of real people.
- You may skip any clip you are uncomfortable with, or stop at any time.
- When you finish, send back your file by the agreed route, then delete the recordings.

## Listeners: writing down what you hear

1. Open your folder. Open `START_HERE.html` in `1_practice` first. After feedback, open the one in `2_main`.
2. Play the clip and type in **"What do you hear?"**.
3. Tick **"Something is unclear, cut off or overlapping"** when that applies. **Notes** is optional.
4. Press **"Save and go to next clip"**. **"Next empty clip"** jumps to unfinished work.
5. Press **"Download my answers"** at the end of every session, and send the final file (for example
   `listener_A_main.csv`). Do not edit it. **"Continue from a downloaded file"** restores your work.

How to write:

| Do | Example |
|---|---|
| Use English letters for Tamil, and normal English spelling for English words | `meeting`, not a Tamil-style respelling |
| Keep the spoken form | They say `veetla`: do not write `veettil` |
| Keep repeats, unfinished words and small words | `da`, `nga`, `aama` |
| Join a Tamil ending to an English word with a hyphen | `office-ku`, `meeting-la` |
| Spell the same Tamil word the same way every time | |
| Take care with endings and negatives | `venum` and `venaam` mean different things |
| Write numbers as the words you hear | `rendu`, `two hundred` |
| Type `[unclear]` for a part you cannot make out, and tick the box | Do not guess |
| Write names as you hear them; say in Notes if unsure | |

Do not translate, summarise or correct grammar. Punctuation and capitals do not matter.

## Adjudicator: settling differences

You get `adjudication.csv` and the audio. Put the sheet next to the `audio` folder. It lists the clips where the two
listeners differ, ticked "unclear", or left a blank. **Never change the `_A` and `_B` columns.** Fill in:

| Column | What to write |
|---|---|
| `adjudicated_transcript` | The **whole** transcript of the clip, as you hear it, following the table above |
| `reason` | Why, briefly. Required when you exclude a clip. Note other spellings you consider equally faithful |
| `exclude` | `yes` if no complete transcript is possible, otherwise empty |
| `adjudicator_id` | Your agreed identifier, on every row |
| `adjudicated_at` | The real date and time with time zone, for example `2000-01-01T18:30:00+05:30` |

- Listen to the whole clip yourself. Neither listener is right by default, and you may write something different
  from both.
- `[unclear]` cannot remain in a transcript. Exclude the clip instead.
- A clip that one listener left blank must be excluded.
- Save as **CSV UTF-8**, so Tamil characters and timestamps survive. Keep the column names.

### Second sheet: marking words

After the transcripts are locked you get `labels.csv`, with **every** kept clip. Do not change `transcript`. In each
column list the matching words exactly as they appear there, separated by `;`. Leave a column empty if there are none.
One word may go in several columns.

| Column | Mark |
|---|---|
| `english` | English words, for example `meeting` |
| `suffix` | Words with a Tamil ending that matters, for example `veetla; office-ku` |
| `negation` | For example `venaam; illa` |
| `person` | Words that show who is acting, for example `varuven` |
| `name` | Names of people, places and products |
| `number` | Numbers and amounts |
| `particle` | Small words such as `da` |
| `labeller_id` | Your agreed identifier, on **every** row, to show that you checked it |

- If another spelling or form is equally faithful, add it after `|`: `two hundred | 200`.
- If a word occurs twice and both count, list it twice.

## Comparison judges

You get `comparison.csv` and an `audio` folder. For each row, play the clip and put one of these in `choice`,
written exactly like this:

| `choice` | Meaning |
|---|---|
| `A` | `transcript_a` is closer to what was said |
| `B` | `transcript_b` is closer |
| `equal` | Both are equally faithful |
| `both_wrong` | Neither is faithful, and neither is clearly better |
| `unjudgeable` | The audio does not let you decide |

Judge what was said, not which reads better or looks more correct. Fill every row. Do not try to guess which system
wrote a transcript. Save as CSV UTF-8.

## Word check (a separate task, only if asked)

Do this only after your own transcription is finished. Open `words.csv`, find the word between `words_before` and
`words_after` (these neighbours may be wrong), and fill:

- `heard`: `1`, `2`, `both` (only the spelling differs), `neither` or `unclear`
- `same_meaning`: `yes`, `no` or `unsure`
- `actual_word`: required when you chose `neither`
