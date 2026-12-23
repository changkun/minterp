# Changelog

What changed in each update, the latest first.

## December 23, 2026

This update corrects single statements in all nine steps and shortens the
tables of step 8. The text of every page is easier to read.

- **Corrected:** [Step 1](01-read.md) said that no part of seed0 that writes
  more than 0.15 writes about the same in every version. It now says this only
  of parts as large as the three heads of seed1 in the table. The blocks left
  out of the table of blocks write 0.11 or less. The page said less than 0.12.
- **Corrected:** [Step 2](02-probe.md) called the reader "slightly behind" the
  lens after the final block. It is behind in all four rows, by up to 5 points.
  The page also said that not all of the gap between known and new pairs is
  memory. It now says that the gap may not all be memory.
- **Corrected:** [Step 3](03-patch.md) said that two parts cannot carry more
  than the whole answer together. It now says that they can hardly carry much
  more. The acting name's position carries 0.10 to 0.15 of a name, where the
  page said a tenth to a seventh. [Step 5](05-features.md) quotes the number
  and is corrected as well.
- **Corrected:** [Step 4](04-circuit.md) gave the losses of head 4.2 as 0.47
  with head 7.0 held and 0.31 with head 8.4 held. They are 0.46 and 0.30. The
  page also said that no set without one of the seven heads carries more than
  0.02. That holds for seed0, and the page now says so.
- **Corrected:** [Step 5](05-features.md) said that the veto head adds zero
  to the other name once the name is averaged out. It adds about zero.
- **Corrected:** [Step 6](06-feature-circuit.md) said that the first row of one
  table is the second plus 0.55 times the third. It is only close to that sum.
- **Corrected:** [Step 7](07-steer.md) gave the doses of Templeton et al. as 5
  or 10 in most examples, and 2 and 20 in others. They are 5 or 10 in most, 20
  in one, and minus 2 in another.
- **Corrected:** Step 7 also said that the dictionary does not read back what
  was written. It reads back 0.71 of it, and the page now says that it does not
  read back all. A random vector as long as `order` takes seed0 from 0.38 to
  0.41 of the way. The page said that it adds 0.02.
- **Corrected:** [Step 8](08-limits.md) said that its eight comparisons of the
  newer kind of dictionary cover two kinds. They cover two widths.
- **Corrected:** [Step 9](09-stack.md) said at the start that the library gives
  the same numbers. It now names the exception, a helper that expects changed
  weights.
- **New:** Step 8 has a small table that compares two changes to a dictionary:
  another kind, and another seed. Three long tables now list only the rows that
  differ, or only those that agree.
- **New:** The landing page says what interpretability is. It also gives the
  disk space, the time and the computer behind the times.
- **New:** If you train your own models, the scripts of steps 4 to 8 now follow
  your earlier results. They use the published ones only where you have none.
- **Wording:** All nine steps and the landing page are written in plainer
  sentences. Terms and symbols are explained where they first appear.
- **Figures and films:** The arrows of the circuit in step 4 stand further
  apart. Three plots of steps 2 and 5 name the line of a random guess. Negative
  cells in steps 3 and 4 show a minus sign.

## December 6, 2026

- **New:** The book has a Chinese edition, with all nine steps, the landing page
  and plots with Chinese labels.
- **New:** The site carries the book's name, *Interpretability by Hand*.

## November 23, 2026

- **New:** [Step 8](08-limits.md) has a section on a newer kind of dictionary,
  called batch top-k. Its latents survive a change of seed no better than those
  of the plain kind. A fifth to more than a third of them stayed at the
  direction they started from. Steps [5](05-features.md) and [9](09-stack.md)
  point to it.

## November 22, 2026

First publication, with nine steps on a story model that trains on a laptop,
from reading its activations to steering it. Step 8 repeats the measurements
with other seeds and on an open model, and step 9 covers the common libraries.
