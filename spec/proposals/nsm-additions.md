# Proposal: NSM coverage for Tesh

Status: draft 4, agreed with the NSM review (three rounds). Implemented in grammar 0.5 and lexicon pilot-0.3.

## Why

Measured against the 65 semantic primes of Natural Semantic Metalanguage (Goddard and Wierzbicka), Tesh (lexicon pilot-0.2, grammar 0.4) covers 22 directly, 16 partly through grammar, and lacks 27. The gaps cluster in evaluation, size and degree, quantity, deixis, time order and duration, space, modality, happening, living, topic, and the relational substantives.

Tesh does not adopt NSM's claim of universality, and its roots stay broad on purpose. The aim is narrower: a Tesh speaker should be able to say what any NSM explication says, each prime with a direct exponent or one stated, regular construction, and the main valency options of each prime expressible without ambiguity.

## Principle: each gap goes where Tesh already puts that kind of meaning

| Kind of meaning | Tesh class | Additions |
|---|---|---|
| Events, states and relations | process roots | happen, live, good, bad, big, small, true, above, below, near, far, inside, touch |
| Things | entity roots | side, part, kind |
| Clause modifiers | operators (`not`, `return`) | very, more, can, maybe |
| How many | quantifiers (`all`, `none`) | one, two, some, many, few |
| Pointing and identity | determiners (new class, beside quantifiers) | this, same, else |
| Order of clauses | links | before, after |
| How a participant joins | roles | about, like |

Everything else stays: process-first clauses, currents for the shape of time, no tense, no number unless a quantifier gives it.

## 0. Participants of states

- **Bearer.** The bearer of a state is `lead`, as in the existing copula rule (`remain-hold: X-lead, Y-as`). This holds for every state root: good, bad, big, small, true, above, below, near, far, inside, touch. A second participant of a relational state (what X is above, inside, near, touching, good for) is `toward`.
- **Witness** stays for processes that befall someone: pain, tiredness, forgetting, dying, being happened to. Tiredness is `rest-go: they-witness`, as in SKILL.md; it is a process that befalls, not a state with a bearer.
- **Site without a bearer.** A state that holds of a scene rather than of a participant keeps a `through` site: "the sky is bright" stays `light-hold: air-through` (SKILL.md step 6).
- **Possessors in state clauses** attach by compound, so `through` is free for the site: "my house is big" is `big-hold: mi+place-lead`. This overrides the default of possessor as `through` (step 7) only in state clauses.

Examples: "The house is big": `big-hold: place-lead`. "The bird is above the tree": `above-hold: air+animal-lead, plant-toward`. "This is good for you": `good-hold: this+other-lead, yu-toward`.

## 1. New roots (16)

| Sym | Word | Class | Covers | NSM prime |
|---|---|---|---|---|
| ⌁ | happen | process | happen, occur, take place, befall | HAPPEN |
| ≬ | live | process | live, be alive, dwell (of a living being) | LIVE |
| ⩓ | good | process | good, well, fine, morally right | GOOD |
| ⩔ | bad | process | bad, badly, wrong (morally), not as it should be | BAD |
| ▰ | big | process | big, large, great in size or amount | BIG |
| ▱ | small | process | small, little in size | SMALL |
| ⊨ | true | process | true, correct, right (of what is said or thought) | TRUE |
| ⌃ | above | process | be above, over, on top of | ABOVE |
| ⌄ | below | process | be below, under, beneath | BELOW |
| ⊶ | near | process | be near, close to | NEAR |
| ⊷ | far | process | be far, distant from | FAR |
| ◙ | inside | process | be inside, within, enclosed by | INSIDE |
| ⊺ | touch | process | touch, be in contact with | TOUCH (contact) |
| ◧ | side | entity | side, one side, edge | SIDE |
| ⟓ | part | entity | part, piece, member of a whole | PART |
| ⌘ | kind | entity | kind, sort, type | KIND |

Changes to existing Covers: `grow` loses "live" (now `live`); `make` keeps "do"; `bad` does not cover harm (that is `hurt`).

**Frames.**

- HAPPEN: the event is `lead`, the one it happens to is `witness`, a place is `through`. "Something bad happened to me": `happen-settle: bad+other-lead, mi-witness`. "Something happened here": `happen-settle: other-lead, this+place-through`.
- LIVE: the living one is `lead`; a place is `through`; a duration is a `through` participant (section 7). "She lived a long time": `live-settle: they-lead, big+time-through`.
- DIE: `end` used of a living being, with the one who dies as `witness`: `end-settle: they-witness`.
- TRUE: predicates of a proposition, so its bearer is `that`: "Maybe it is true": `maybe true-hold: that-lead ; <clause>`. With no stated clause, "that is true" is `true-hold: this+other-lead`.
- GOOD and BAD evaluate things and events: of a thing as a modifier (`good+person` a good person), of a state of affairs through its clause ("it is good that you came": `good-hold: that-lead ; move-settle: yu-lead`), of someone affected with `toward` ("bad for you": `bad-hold: X-lead, yu-toward`), and manner ("well") with the `like` role: `speak-go: they-lead, good+other-like` "speaks well".
- Space: ABOVE, BELOW, NEAR, FAR, INSIDE and TOUCH share one frame: figure `lead`, ground `toward`. "It is inside the house": `inside-hold: other-lead, place-toward`. Plain location ("in the house", "at the market") is BE SOMEWHERE and stays `remain-hold: X-lead, Y-through`; `inside` is only for enclosure.
- PART: "X is part of Y": `remain-hold: X-lead, Y+part-as`. "The body has two sides": `take-hold: body-lead, two+side-toward` (the have frame, section 9).
- KIND: the kind is the head and the class it is a kind of is its modifier: `animal+kind` a kind of animal. "A bird is a kind of animal": `remain-hold: air+animal-lead, animal+kind-as` (Tesh has no bird root; `air+animal` is a flying animal). "This kind": `this+kind`.
- **X of a kind.** In a ref of the form `[QUANT or DET]+kind+X`, the quantifier or determiner applies to `kind`, and the ref means "X of that kind": `this+kind+person` someone of this kind, `one+kind+person` people of one kind, `many+kind+other` things of many kinds (contrast `many+other+kind`, many kinds of thing). Bare `kind+X` is "an X of some kind". `X+kind` stays "a kind of X". This is the only place where a quantifier or determiner does not scope over the whole ref.

## 2. New operators (4)

| Sym | Word | Meaning | Sound |
|---|---|---|---|
| ⇈ | very | to a high degree | root +4 dB, with a second copy 30 ms later at -6 dB (thickened) |
| ⇡ | more | to a greater degree; with `not`, anymore | root level ramps from -6 dB to +3 dB across its length |
| ⟠ | can | someone can do something; something can happen | the root's first 120 ms is heard once before it, at -12 dB (the act foreshadowed) |
| ≀ | maybe | maybe, perhaps (the speaker is not sure) | 4 Hz tremolo, depth 0.5, on the root |

**Scope decides order.** Operators stack and the leftmost has the widest scope: `not can speak-go` "cannot speak"; `can not speak-go` "is able not to speak"; `maybe not true-hold` "maybe it is not true"; `not maybe true-hold` "it is not that maybe it is true". There is no fixed order.

**The readings of clause-level `more`:**
- with a `from` participant: comparative ("bigger than"), section 4;
- with `not` and no `from`: anymore (`not more live-go: they-lead` "they are not alive anymore");
- otherwise: to a greater degree (`more feel-go: mi-lead` "I feel it more").

The additive reading ("more food", "something more") is only in refs (section 3). A process that is ending, rather than no longer holding, keeps `fade`.

**Permission** is not a prime and has no operator. It is said as NSM says it, as a speech act: "you may go" is "I say: you can go": `speak-go: mi-lead, yu-toward, that-toward ; can move-go: yu-lead`.

`lean` keeps intention, wishes and expectation. `maybe` is uncertainty, which `lean` no longer has to carry.

## 3. Degree inside a participant

`very` and `more` also attach inside a ref. Each degree prefix modifies the element right after it: a quantifier, a modifier root, or the head.

- `very+many+person` very many people, `very+few+other` very few things.
- `very+big+place` a very big place.
- `more+other` something more, `more+food` more food, `one+more+other` one more thing, `many+more+person` many more people.

On an entity head only `more` is meaningful ("more people"). The validator checks that the element right after `very` is a quantifier or a process root; `very+place` and `very+person+place` are invalid. Degree prefixes do not count toward the compound limit.

A degree prefix in a ref has no standard: `more+big+place` is "a bigger place", never "bigger than Y". A comparison with a standard takes the clause form, joined by a coreferent clause: "a place bigger than this one" is `... place-toward ; more big-hold: place-lead, this+place-from`.

## 4. Comparison and identity: the standard is `from`

The standard of comparison or identity is a `from` participant, in two frames only:
- the clause has the `more` operator: "you are bigger than me": `more big-hold: yu-lead, mi-from`;
- `same` sits on an `as` participant (the predicative frames "X is the same as Y", "did the same as Y"): "this is the same as that": `remain-hold: this+other-lead, other-from, same+other-as`; "I did the same as you": `make-settle: mi-lead, yu-from, same+other-as`.

In every other clause `from` keeps its ordinary meaning (origin, source). Anaphoric "the same" has no standard: "the same person came from the city" is `move-settle: same+person-lead, place-from`, with the city as origin. A cause is always a `cause` link, never `from`, in a clause that has a standard.

## 5. New quantifiers (5)

| Sym | Word | Meaning | Sound |
|---|---|---|---|
| ⦶ | one | exactly one | participant with a single 10 ms click at its onset |
| ⦷ | two | exactly two | two copies, 120 ms apart |
| ∃ | some | some, part of a set or an amount | two copies, 25 ms apart, the second at -9 dB |
| ⧻ | many | many, much, a lot | five copies over 80 ms, each 2 dB quieter |
| ⨼ | few | few, little, not much | participant thinned to two grains (its first 80 ms, then 60 ms after a 60 ms gap) |

Quantifiers come first in a ref and do not count toward the compound limit. A quantifier scopes over the whole ref that follows it (`many+animal+kind` many kinds of animal), except in the X-of-a-kind form (section 1). Mass and count are not distinguished (NSM's MUCH~MANY and LITTLE~FEW are one prime each). Numbers above two remain a noted loss.

## 6. New class: determiners (3)

| Sym | Word | Meaning | Sound |
|---|---|---|---|
| ⌖ | this | this, the one here, pointing | a 60 ms call at E5 (659 Hz) at the participant's onset, panned with it |
| ≗ | same | the same, identical | the participant's first 60 ms repeated at its end |
| ≠ | else | other, else, another (not the same one) | the participant shifted a semitone up for its second half |

A determiner follows the quantifier (and the quantifier's degree prefix), precedes the head and its degree prefix, and does not count toward the compound limit. Here and now are compounds: `this+place` here, `this+time` now, `this+other` this (thing). `same+person` the same person; `else+person` someone else; `else+other` something else; `else+part` the other part. Determiners differ from pronouns: `mi+place` is "my place" (possession), `this+place` is "this place" (deixis). The root `other` stays SOMETHING~THING; OTHER~ELSE is the determiner `else`.

## 7. Time: order, moments and duration

**Links (2).**

| Sym | Word | `A link B` means | Sound in the gap |
|---|---|---|---|
| ≺ | before | A, before B | two clicks, 2 kHz then 1 kHz, 40 ms apart |
| ≻ | after | A, after B | two clicks, 1 kHz then 2 kHz, 40 ms apart |

` ; ` stays "A, and B" (sequence without a stated relation). `before` and `after` order clauses; they do not place them relative to now, so Tesh stays without tense. "Before this happened, ..." is `... before happen-settle: this+other-lead`.

**Time participants** are `through` participants headed by `time`:

| NSM | Tesh |
|---|---|
| at some time (WHEN~TIME) | `time-through` (Tesh has no definiteness) |
| now | `this+time-through` |
| at the same time | `same+time-through` |
| in one moment | `one+time-through` |
| a long time | `big+time-through` (very long: `very+big+time`) |
| a short time | `small+time-through` |
| for some time | `some+time-through` (duration only) |

Repetition ("once", "twice", "again") stays with the `echo` current and the `return` operator; `one+time` never means "once".

- "In one moment everything changed": `move-settle: all+other-lead, one+time-through`.
- "I saw you once": `observe-settle: mi-lead, yu-toward` (a single event is `settle`; "only once" as against more often is a noted loss).
- "I saw you again and again": `observe-echo: mi-lead, yu-toward`.

## 8. New roles (2)

| Sym | Word | The participant... | Sound |
|---|---|---|---|
| ⊸ | about | is what the speaking, thinking, knowing, feeling or hearing is about (topic) | participant at -3 dB with a 30 ms pre-delay, slightly behind the root |
| ∝ | like | is what the process or a participant resembles; the way it is done | comb filter at 8 ms, 50% wet (a blurred likeness), center |

Role order becomes: lead, with, through, toward, from, between, about, as, like, witness.

- "Many people can say bad things about you": `can speak-go: many+person-lead, bad+other-toward, yu-about`.
- "I know something about you": `know-hold: mi-lead, other-toward, yu-about`.
- `as` stays identity or form ("as a teacher"); `like` is resemblance and manner ("sings like a bird": `speak-go: they-lead, air+animal-like`; "do it like this": `make-settle: yu-lead, this+other-like !`). Tesh `as` is not NSM AS; NSM AS (similarity) is Tesh `like`.

## 9. Frames for existing roots that carry primes

- **DO** (`make` used as doing): the doer is `lead`, the thing done is `as`, the one it is done to or for is `toward` (patient and beneficiary are deliberately merged), a companion is `with`, an instrument is `through`. "I want to do something good for you": `want-lean: mi-lead, that-toward ; make-lean: mi-lead, yu-toward, good+other-as`. Without an `as` participant, `make-X: Y-toward` means "make Y"; "do something to Y" always has the thing done as `as` (at least `other-as`).
- **WANT**, wanted or not, takes `lean` (SKILL.md: wishes are `lean`): `not want-lean: mi-lead, else+other-toward` "I don't want anything else".
- **THERE IS**: `remain-hold: X-lead`. **BE SOMEWHERE**: `remain-hold: X-lead, Y-through`. **BE SOMEONE/SOMETHING**: `remain-hold: X-lead, Y-as`. Within these, a possessor of X or Y is attached by compound, so `through` is only the place.
- **MINE** and having: "this is mine": `take-hold: mi-lead, this+other-toward`; "the body has two sides": `take-hold: body-lead, two+side-toward`; attributively by compound, `mi+other`.
- **PEOPLE**: bare `person` (Tesh has no number); generic "people say" may also be `they`. **SOMEONE**: bare `person`, or `one+person` when the singular matters.
- **WORDS**: `speak+part` (words); `speak+pattern` stays language, conversation.

## Grammar changes

Word form:

```
CLAUSE      := (OP " ")* ROOT "-" CURRENT [": " PARTICIPANT (", " PARTICIPANT)*]
OP          := "not" | "return" | "very" | "more" | "can" | "maybe"
LINK        := " ; " | " cond " | " cause " | " so " | " but " | " before " | " after "
REF         := "that" | [[DEG "+"] QUANT "+"] [DET "+"] [DEG "+"] (PRONOUN | WORD) ("+" (PRONOUN | WORD))*
QUANT       := "all" | "none" | "one" | "two" | "some" | "many" | "few"
DEG         := "very" | "more"
DET         := "this" | "same" | "else"
ROLE        := "lead" | "with" | "through" | "toward" | "from" | "between" | "about" | "as" | "like" | "witness"
```

Symbol form:

```
CLAUSE      := OPSYM* ROOTSYM+ CURRSYM [" : " PARTICIPANT (" " PARTICIPANT)*]
PARTICIPANT := ("⋯" | [[DEGSYM] QUANTSYM] [DETSYM] [DEGSYM] (PRONSYM | ROOTSYM)+) ROLESYM
LINK        := " ; " | " ⇒ " | " ∵ " | " ∴ " | " ⊥ " | " ≺ " | " ≻ "
```

`very` and `more` are operators before a root and degree prefixes inside a ref; position decides. The degree prefix after the determiner modifies the next element (a modifier root or the head). Quantifiers, degree prefixes and determiners do not count toward the compound limit of three.

## Skill changes beyond the tables

- `that`: the content of a thought, a statement or a perception, **or a state of affairs** that is evaluated or asserted (with `good`, `bad`, `true`).
- Procedure step 9 ("times are not expressed"): times and durations are now `time` participants (section 7); only clock and calendar times remain a noted loss.
- "Other quantities are not expressed": numbers above two remain a loss; one, two, some, many and few are quantifiers.
- "Ability and permission have no current": ability is `can`; permission is the speech-act explication (section 2).
- Lookalike rule: add pairs to avoid in symbol form: `≬` live with `⋈` between, `◙` inside with `◎` observe, `▰`/`▱` big/small with each other, `⦶`/`⦷` one/two with each other, `⊸` about with `⊶`/`⊷` near/far, `⊨` true with `⊢` and `|=`. Every Tesh symbol must be unchanged by Unicode NFKC normalization (no compatibility decomposition), so that input paths that normalize cannot turn a symbol into ASCII.

## Coverage after the proposal

| NSM prime | Tesh |
|---|---|
| I, YOU | `mi`, `yu` |
| SOMEONE, PEOPLE | `person` (`one+person` if singular matters); generic people also `they` |
| SOMETHING~THING | `other` |
| BODY | `body` |
| KIND, PART | `kind` (and the X-of-a-kind form), `part` |
| THIS, THE SAME, OTHER~ELSE | determiners `this`, `same`, `else` |
| ONE, TWO, SOME, ALL, MUCH~MANY, LITTLE~FEW | quantifiers `one`, `two`, `some`, `all`, `many`, `few` |
| GOOD, BAD | `good`, `bad` |
| BIG, SMALL | `big`, `small` |
| THINK, KNOW, WANT, DON'T WANT, FEEL, SEE, HEAR | `think`, `know`, `want`, `not want`, `feel`, `observe`, `listen` |
| SAY, WORDS, TRUE | `speak`, `speak+part`, `true` |
| DO, HAPPEN, MOVE | `make` (DO frame), `happen`, `move` |
| THERE IS, BE SOMEWHERE, BE SOMEONE, MINE | `remain` frames; `take-hold` and `mi+` compounds |
| LIVE, DIE | `live`, `end` with `witness` |
| WHEN~TIME, NOW, BEFORE, AFTER | `time`, `this+time`, links `before`, `after` |
| A LONG TIME, A SHORT TIME, FOR SOME TIME, MOMENT | `big+time`, `small+time`, `some+time`, `one+time`, as `through` |
| WHERE~PLACE, HERE, ABOVE, BELOW, FAR, NEAR, SIDE, INSIDE, TOUCH | `place`, `this+place`, `above`, `below`, `far`, `near`, `side`, `inside`, `touch` |
| NOT, MAYBE, CAN, BECAUSE, IF | `not`, `maybe`, `can`, link `cause`, link `cond` |
| VERY, MORE | `very`, `more` (operators and degree prefixes) |
| LIKE~AS~WAY | role `like` |
| (valency) ABOUT | role `about` |

## Worked examples

| Source | Tesh (word form) |
|---|---|
| Something bad happened to me. | `happen-settle: bad+other-lead, mi-witness` |
| I want to do something good for you. | `want-lean: mi-lead, that-toward ; make-lean: mi-lead, yu-toward, good+other-as` |
| This is very big. | `very big-hold: this+other-lead` |
| You are bigger than me. | `more big-hold: yu-lead, mi-from` |
| Many people can say bad things about you. | `can speak-go: many+person-lead, bad+other-toward, yu-about` |
| Maybe it is not true. | `maybe not true-hold: that-lead ; <clause>` |
| The same thing happened here now. | `happen-settle: same+other-lead, this+place-through, this+time-through` |
| The same person came from the city. | `move-settle: same+person-lead, place-from` |
| Before you came, two birds were near the tree. | `near-hold: two+air+animal-lead, plant-toward before move-settle: yu-lead` |
| One part of the body touches the ground. | `touch-go: one+body+part-lead, ground-toward` |
| They sing like birds. | `speak-go: they-lead, air+animal-like` |
| She lived for a very long time. | `live-settle: they-lead, very+big+time-through` |
| I don't want anything else. | `not want-lean: mi-lead, else+other-toward` |
| They are not alive anymore. | `not more live-go: they-lead` |
| You may go. | `speak-go: mi-lead, yu-toward, that-toward ; can move-go: yu-lead` |
| Someone of this kind can do very bad things. | `can make-go: this+kind+person-lead, very+bad+other-as` |
| Very many people died. | `end-settle: very+many+person-witness` |

## Implementation impact

- Grammar 0.5: operators, quantifiers, links and roles extended; new determiner class; degree prefixes in refs; the X-of-a-kind scope exception; REF and PARTICIPANT rules in both forms; role order. Parser, formatter and checks in TS and Python.
- Sound: one rule each for 4 operators (the same treatment on the participant when used as a degree prefix), 5 quantifiers, 3 determiners, 2 links and 2 roles, all fixed DSP, mirrored in both renderers; golden vectors extended.
- Lexicon pilot-0.3: 16 roots (56 roots), generated, picked and inscribed as before; Strata glyphs for every new symbol in its class's construction; `grow` loses "live".
- Skill: tables, the state participants rule, the frames, the changes above, examples.

## Changes from draft 2

- The standard reading of `from` only under `more`, or with `same` on an `as` participant; anaphoric `same` leaves `from` as origin (N1).
- REF grammar admits a degree prefix before the quantifier and before the head; `very` on an entity head is invalid (N2).
- X-of-a-kind form `[QUANT or DET]+kind+X` (N3).
- Symbols re-picked: live ≬, many ⧻, few ⨼, part ⟓; also big ▰ and small ▱ (the hexagons were near the pentagons of person and animal), kind ⌘; lookalike pairs added to the skill (N4).
- New root `inside`; BE SOMEWHERE stays `remain` with `through` (N5).
- Participants of states: witness for what befalls, a `through` site for bearerless scenes, possessors by compound in state clauses (m1).
- DIE with `witness` (m2). The three readings of clause `more` (m3). Bare `time-through` for "at some time", `some+time` for duration only (m4). PART "has" via `take-hold` (m5). Permission as a speech act (m6). `other-from` in the same-as example (m7). WANT always `lean` (m8). Patient and beneficiary merge noted (m9). `that` definition and procedure steps updated (m10).

## Changes from draft 3

- `inside` covers enclosure only; plain location stays `remain` with `through`; the example uses `place` (m1, m2).
- Bare `kind+X` is "an X of some kind"; the gloss of `many+kind+other` corrected (m3, m4).
- Validator check for `very`; comparatives with a standard only in clause form (m5, m6).
- One and two are `⦶` and `⦷` (no NFKC decomposition, unlike `¹` and `²`); NFKC stability is a symbol rule; `⊸` added to the lookalike pairs (m7).
- Worked contrast of "once", "in one moment" and "again and again" (m8).
