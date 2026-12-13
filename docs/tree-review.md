# Skill tree review - 2026-12-12

Steps 1-5 of making the tree accurate. Steps 1, 2 and 5 are applied. Step 3 is
a list of what's missing. Step 4's eleven proposals were all approved and applied on 2026-12-13.
No API credit was used for any of it.

## Step 1 - Midpoint (applied)

- New GCSE doorway **Midpoint of two points**. It rests on coordinates,
  negatives and the new **Halving a number, odd or negative** (11 -> 5.5,
  -7 -> -3.5).
- The old "midpoint and distance" skill is now **Distance between two
  points**. It rests on coordinates, negatives, the new **Pythagoras'
  theorem**, and surds. Pythagoras rests on the new **Squares and square
  roots**.
- **Coordinates** now rests on negatives.
- 25 hand-written questions, checked by hand: 5 per new skill, plus 5 for
  distance. The 6 questions that asked for midpoint and distance together are
  retired.
- Your test walk now goes: halving (held), then coordinates (wrong), then
  negatives, asked twice before it's named. Before, it was coordinates twice,
  then named, with nothing below it checked.

## Step 2 - The skills with nothing underneath (applied)

These skills really are bedrock: negatives, BIDMAS, index notation, "if two
things multiply to zero, one of them is zero", squares and roots, Pascal's
triangle, what an equation means, like terms, factor pairs, what a fraction
means, and place value.

Changed:
- **Unit value** now rests on place value. All its answers are decimals, such
  as GBP 1.60.
- Four questions retired:
  - a negatives question that also needs order of operations
    (-7 + (-3)(-2) - 4)
  - an index notation question whose "right" answer calls 7^2 "7 multiplied
    by itself once"
  - a place value question with two answers a careful student could defend
  - a unit value question written with letters (C/n)

## Step 3 - What the GCSE specification asks that ownIT can't start from

These come from the DfE GCSE subject content, which AQA, Edexcel and OCR all
follow. Biggest first:

1. **Geometry and measures.** This is almost all missing; Pythagoras is the
   only geometry skill. Missing:
   - angles (parallel lines, polygons)
   - area and perimeter, circles, volume and surface area
   - trigonometry (SOHCAHTOA, exact values, sine and cosine rules)
   - similarity and congruence, transformations, bearings
   - constructions and loci, circle theorems, vectors
2. **Number.**
   - rounding, significant figures and estimation
   - error intervals and bounds
   - prime factors, HCF and LCM as questions in their own right
   - recurring decimals to fractions
   - the product rule for counting
3. **Ratio and rates.**
   - speed, density and pressure
   - compound interest, growth and decay
   - inverse proportion
   - unit conversions, scale drawings and maps
4. **Algebra and graphs.**
   - real-life and distance-time graphs
   - drawing and reading quadratic graphs (roots, turning points)
   - recognising graph shapes, and transformations of graphs
   - equation of a circle
   - iteration
   - nth term of a quadratic sequence
   - algebraic proof
5. **Statistics and probability.**
   - charts: pie charts, scatter graphs and correlation, cumulative frequency,
     box plots, histograms
   - sampling
   - Venn diagrams
   - tree diagrams as their own question

Suggested order: geometry and the number gaps first, because they carry the
most Foundation marks.

## Step 4 - Links that don't match how the question is done (all applied)

Applied with three additions: no probability question subtracted from 1, so
nothing needed fraction arithmetic kept; the two ordering questions with
fractions or percentages were retired and replaced, since they also had
negatives; fraction to decimal also rests on dividing to a decimal.

I wrote out how each of the GCSE doorway questions is actually solved and
compared it with what each one rests on. Each line says what I'd change and
why.

**A fraction skill used where no fraction work happens.** This is the same
kind of mistake as midpoint resting on surds:
1. *Probability of an event* and *Probability from data* rest on fraction
   arithmetic (adding, multiplying and dividing fractions). The only fraction
   work in them is giving the answer in simplest form. Change it to
   **equivalent fractions**.
2. *Median of a list* rests on fraction arithmetic, but averaging the middle
   two values is adding and halving. Change it to **halving a number**.
3. *Mean of a list* and *Mean from a frequency table* rest on fraction
   arithmetic, but the work is dividing a total by a count, often to a
   decimal (23 / 4 = 5.75). Add a new skill, **dividing to a decimal**, and
   use it in place of fraction arithmetic. Mean of a list also says its
   questions include negatives, but it doesn't rest on negatives. Add
   negatives.

**Statistics walks that end up in fractions and percentages:**

4. *Order a list* rests on ordering fractions, decimals and percentages.
   Ordering decimals and negatives only needs place value and negatives.
   Remove that link. At the moment a student stuck on a median or a range
   gets walked into percentage conversion.
5. *Modal and median class* rests on ordering a list, but a grouped frequency
   table is already in order. Remove that link.
6. *What an average is* rests on what a fraction means, which an average
   doesn't use. Remove that link.

**Something used but not linked:**

7. *Fraction to decimal* rests only on place value. Add **what a fraction
   means**: 3/8 = 0.375 is top divided by bottom.
8. *Evaluate a negative, fractional or zero power*: 8^(2/3) needs a cube
   root. Add **squares and roots**. Cube roots would need adding to that
   skill too.
9. *Factorising a quadratic*: x^2 - x - 6 needs factor pairs with signs.
   Add **negatives**.
10. *Solving with brackets* and *Unknown on both sides*: I first said 9 of
    their 10 questions had fraction answers. That was wrong. The scan had
    counted fractions among the wrong options, which are fine. Only one
    question had a fraction answer (x = -7/2). **Decided:** the questions
    that check solving have whole-number answers, because a fraction answer
    mixes in a second skill. The one question is retired and replaced, and
    the four solving skills now say so in their descriptions.
11. *Simplify an expression with roots and powers* rested on algebraic
    fractions. **Decided:** roots and powers rest on number fractions where
    needed (a reciprocal for negative powers), never on algebraic fractions.
    Both links are changed: this skill and *rewrite in index form*. A test
    now checks that no roots-or-powers skill reaches algebraic fractions.

**Steps the existing audit already lists as missing for GCSE doorways.**
These need new skills, not new links. For example:
- fraction of an amount: divide by the bottom, times by the top
- median: count in from both ends
- median class: running totals
- expected number: probability x number of trials
- Pythagoras: deciding whether to add or subtract the squares
- completing the square: the completing step

These are in `data/assembly_audit.json`. 18 GCSE doorways have one.

## Step 5 - Questions that can fail for a reason outside their skill (applied)

I scanned all 1,000 live questions for letters, negatives, decimals and
fractions that the skill doesn't rest on. Most flags were false alarms: units
like "200g" read as letters, and minus signs read as negative numbers. I read
the GCSE ones by hand.

- Retired 3 questions that asked for an expression in letters inside a
  plain-number skill: 20% of x, x in terms of y for a reverse percentage, and
  1 - p for "not happening".
- The scan also turned up proposals 3, 7 and 10 above. Those are graph
  changes, not bad questions.
- The A-level skills were flagged too. Calculus questions use letters by
  nature, so the scan can't judge them. Checking them properly means reading
  them, the same way I read the GCSE ones.

## Step 6 - Later

Once students are using ownIT, test every link against their answers. If B
really sits under A, students who get A right almost always get B right. A
link where many pass A but fail B is wrong.
