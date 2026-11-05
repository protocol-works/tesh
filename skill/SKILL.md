---
name: tesh
description: Translate any sentence, in any human language, into Tesh, the ABSRD spoken register for relational grammar. Outputs Tesh text in symbol form and word form, ready for the Tesh synthesizer. Use when asked to translate into Tesh, or to speak or write in Tesh.
version: 0.10.0
lexicon: pilot-0.4
---

# Tesh

Tesh is a relational notation that can be rendered as sound. A Tesh clause names a **process** first, then lists the **participants** that join it, each with a **role**. There is no subject, no copula, no tense, no gender, no number, no articles and no word order to preserve. You translate meaning, not grammar, so the source may be any human language.

Every element has a **symbol** and a **word alias**. The two spellings are equivalent. You always output both.

**Work in word form.** Reason and write the word form first, then transcribe it to symbol form one element at a time from the tables below. Word form costs fewer tokens and cannot contain lookalike characters. If your output goes straight to the synthesizer, the `Word:` line is what it reads; the synthesizer accepts both forms and can derive the symbol form itself (`tesh format`).

Your output is Tesh text, which the Tesh synthesizer turns into sound; it must be valid against the grammar below, because the synthesizer rejects invalid text rather than repairing it.

## Output format

Reply with exactly these blocks, in this order:

````
```
Symbol: <symbol form>
Word:   <word form>
```
Notes:
- <one line per loss, compound, coin proposal, reading choice or provisional rule used>
````

The Symbol and Word lines are always inside one fenced block; `Notes:` follows outside it.

Routine losses that every translation has (tense, number, gender, articles, definiteness) are not noted unless the claim depends on them. Everything else lost goes, briefly, in `Notes:`. If the source is ambiguous, translate the most likely reading and name the other in `Notes:`. Omit `Notes:` only if there is nothing to note. Never add commentary outside these blocks unless the user asks. For several input sentences, translate them as one utterance unless the user asks for separate translations.

## Grammar

```
UTTERANCE   := SENTENCE (" . " SENTENCE)*
SENTENCE    := CLAUSE (LINK CLAUSE)* [" ?" | " !"]

# word form
LINK        := " ; " | " cond " | " cause " | " so " | " but " | " before " | " after "
CLAUSE      := (OP " ")* ROOT "-" CURRENT [": " PARTICIPANT (", " PARTICIPANT)*]
ROOT        := WORD ("+" WORD)*
PARTICIPANT := REF "-" ROLE
REF         := "that" | NUM | [[DEG "+"] QUANT "+" | NUM "+"] [DET "+"] [DEG "+"] (PRONOUN | WORD) ("+" (PRONOUN | WORD))*
NUM         := DIGIT ("+" DIGIT)*
DEG         := "very" | "more"

# symbol form
LINK        := " ; " | " ⇒ " | " ∵ " | " ∴ " | " ⊥ " | " ≺ " | " ≻ "
CLAUSE      := OP* ROOTSYM+ CURRSYM [" : " PARTICIPANT (" " PARTICIPANT)*]
PARTICIPANT := ("⋯" | DIGITSYM+ | [[DEGSYM] QUANTSYM | DIGITSYM+] [DETSYM] [DEGSYM] (PRONSYM | ROOTSYM)+) ROLESYM
```

- A clause with no participants is valid: `light-fade` / `✶↓`.
- Write participants in role order: lead, with, through, toward, from, between, about, as, like, witness. Two participants with the same role keep source order.
- In symbol form there are no hyphens or commas. Root symbols run together until the current symbol; a participant's symbols run together until its role symbol.
- `?` and `!` mark the whole sentence and come once, after its last clause: `◎→ : ○▸ ◇⇀ ?`, `✶↓ ?`.

## Currents (replace tense, aspect and most modality)

A current describes the **shape** of a process in time, not when it happens. Past, present and future collapse. Choose by shape first: use `go` only when no other shape applies. A general truth about remembering is still `echo`; a general truth about disappearing is still `fade`.

| Sym | Word | Use for |
|---|---|---|
| ↗ | bud | starting, emerging, becoming, "begins to"; a bare "begin" with no stated process is `make-bud` |
| → | go | ongoing or habitual processes; general truths about processes (default) |
| ⊡ | hold | stable states and identities; general truths about states; results that still stand |
| ↘ | settle | completed, concluded, came to rest (most simple past events) |
| ↺ | echo | repeated, recurring, remembered, "again and again", "used to" |
| ↓ | fade | ending, decreasing, disappearing, forgetting, dying |
| ↝ | lean | intended, expected, about to, wishes, plans, obligation ("must", "should"), most future |

- A completed act whose result is the point ("we have built it, and it stands") is `hold`; a completed event is `settle`.
- Ability and possibility ("can") are the operator `can`; uncertainty ("maybe", "perhaps") is `maybe`. Permission ("may") is a speech act: "you may go" → `speak-go: mi-lead, yu-toward, that-toward ; can move-go: yu-lead`.
- In imperatives, choose the current by the shape of the requested process: "remember me" asks for recurring thought, `echo`; "come here" asks for a single motion, `settle` or `go`.

## Roles

| Sym | Word | The participant... | Typical source |
|---|---|---|---|
| ▸ | lead | is the source of the process: it acts, or the process proceeds from it | agent, doer, a system that grows or remembers |
| ∥ | with | takes part alongside a lead, secondarily | "with", "accompanied by" |
| ⊂ | through | is the medium, site, instrument, container or possessor | "in", "at", "by means of", "my" |
| ⇀ | toward | is reached, affected, made or addressed | object, patient, recipient, goal, "to" |
| ↼ | from | is left, or is the origin or cause | source, cause, "from", "because of" |
| ⋈ | between | is one side of a mutual relation, shared equally | reciprocal, "each other", "between" |
| ⊸ | about | is what the speaking, thinking, knowing, feeling or hearing is about | topic, "about", "of", "concerning" |
| ⧉ | as | is the form or identity the process takes | predicate nominal, "as a", "becomes a", "is a"; the thing done (see Frames) |
| ∝ | like | is what the process or a participant resembles; the way it is done | "like", "as if", "in this way", manner adverbs |
| ◌ | witness | undergoes the process without being its source | experiencer of forgetting, pain, tiredness, death; bystander |

**Lead or witness.** Ask: does the process come *from* this participant, or happen *to* it? Remembering comes from the one who remembers: `lead`. Thinking, believing and knowing come from the thinker: `lead`. Forgetting happens to the one who forgets: `witness`. Pain happens to the body: `witness`.

**States.** The bearer of a state is `lead`: "the house is big" → `big-hold: place-lead`; "the bird is above the tree" → `above-hold: air+animal-lead, plant-toward` (a second participant of a relational state is `toward`). `witness` stays for what befalls someone (pain, tiredness, forgetting, dying, being happened to). A state of a whole scene with no bearer keeps a `through` site ("the sky is bright" → `light-hold: air-through`). In state clauses a possessor attaches by compound: "my house is big" → `big-hold: mi+place-lead`.

**`as` and `like`.** `as` is identity or form ("as a teacher"); `like` is resemblance and manner ("sings like a bird" → `speak-go: they-lead, air+animal-like`; "speaks well" → `speak-go: they-lead, good+other-like`).

**Reflexives.** When a lead acts on itself ("we change ourselves"), repeat its ref as `toward`: `move-go: mi+yu-lead, mi+yu-toward`. When nothing acts ("the light goes out", Spanish "se apaga"), drop the reflexive.

**Responsibility stays explicit.** If the source says someone did something on purpose, they are `lead`, never `witness`. If the source omits the agent ("mistakes were made"), leave the agent out and note it; do not invent one.

**Joint action.** Equal initiative ("we built it", "together") is a joint lead: `mi+yu-lead`. Use `with` only when one participant leads and another accompanies. A reciprocal process ("each other", "one another") is not joint action: give each side its own `between` participant, `mi-between, yu-between`.

## Operators

| Sym | Word | Use for |
|---|---|---|
| ¬ | not | negation of the clause |
| ↩ | return | going back to a prior state: "again" after an ending or interruption, "back", "re-" |
| ⇈ | very | to a high degree |
| ⇡ | more | to a greater degree; with a `from` participant, comparative ("bigger than"); with `not`, "anymore" |
| ⟠ | can | someone can do something; something can happen |
| ≀ | maybe | maybe, perhaps: the speaker is not sure |

Operators precede the root: `not observe-settle` / `¬◎↘`. Negation applies to the whole clause; contrastive or idiomatic force is noted as lost.

- **Scope decides order.** The leftmost operator has the widest scope: `not can speak-go` "cannot speak"; `can not speak-go` "is able not to speak"; `maybe not true-hold` "maybe it is not true".
- **Comparison.** Under `more` the standard is a `from` participant: "you are bigger than me" → `more big-hold: yu-lead, mi-from`. A cause is then a `cause` link, never `from`.
- **Anymore.** `not more X` with no `from`: "they are not alive anymore" → `not more live-go: they-lead`. A process that is ending keeps `fade`.
- `lean` keeps intention, wishes and expectation; uncertainty is `maybe`.

## Pronouns

| Sym | Word | Meaning |
|---|---|---|
| ● | mi | speaker (I, me, my) |
| ○ | yu | addressee (you, singular or plural) |
| ◑ | they | any third party: he, she, it, they, one, people; generic "you" ("if you listen" meaning "if one listens") |

Pronouns carry no gender or number. "We" is inclusive (`mi+yu`) unless the context excludes the addressee. Pronouns combine like roots:
- **pronoun + pronoun** is a collective: `mi+yu` / `●○` is inclusive we, `mi+they` / `●◑` is exclusive we.
- **pronoun + root** is possession, the root being the head: `mi+ground` / `●▤` is "my place".

## Links

Clauses in a sentence are joined by a link. The link states how the second clause relates to the first.

| Sym | Word | `A link B` means | Source |
|---|---|---|---|
| ; | ; | A, and B (sequence, or no stated relation) | "and", "then", juxtaposition |
| ⇒ | cond | if or when A, B | "if", "when", "whenever", "once" |
| ∵ | cause | A, because B | "because", "since", "as" |
| ∴ | so | A, therefore B | "so", "therefore", "and so" |
| ⊥ | but | A, but B | "but", "although", "yet", "however" |
| ≺ | before | A, before B | "before", "until" |
| ≻ | after | A, after B | "after", "since" (of time), "once" (of time) |

- "When" and "if" are one link. Tesh has no tense, so a condition and a moment are the same relation.
- Reorder clauses so the link reads correctly: "B because A" becomes `B ∵ A`; "Because A, B" also becomes `B ∵ A`, or `A ∴ B`. Keep the order of the source when either works.
- Links always join **adjacent** clauses. A content clause sits between its main clause and the next link, so in `A ; content but B` the `but` joins the content to B. If the contrast belongs to the main clause, put the main clause last or split into two sentences with ` . `.
- `before` and `after` order clauses; they do not place them relative to now, so Tesh stays without tense. "Before this happened, ..." → `... before happen-settle: this+other-lead`.
- A content clause (below) always follows its main clause with ` ; `.

## Content

The participant `that` / `⋯` stands for the content of a thought, a statement or a perception: what is said, thought, seen or asked; or for a state of affairs that is evaluated or asserted ("it is good that you came" → `good-hold: that-lead ; move-settle: yu-lead`; "maybe it is true" → `maybe true-hold: that-lead ; ...`). Its clause follows directly, joined with ` ; `.

- "She told me that the river remembers everything" → `speak-settle: they-lead, mi-toward, that-toward ; think-echo: water-lead, all+other-toward`.
- `that` takes no quantifier and no compound. If a clause has two `that` participants, their content clauses follow in the same order.
- Use `other`, not `that`, for a thing ("I see something"). Use `that` only when the participant is itself a clause.

## Quantifiers

A quantifier can begin a participant ref. It does not count toward the three-element compound limit, and it scopes over the whole ref that follows (`many+animal+kind` many kinds of animal).

| Sym | Word | Meaning | Example |
|---|---|---|---|
| ∀ | all | all, every, each, everything | `all+other` / `∀◇` everything; `all+person` / `∀⬠` everyone |
| ∅ | none | no, none, nothing, nobody | `none+other` / `∅◇` nothing; `none+person` / `∅⬠` nobody |
| ⦶ | one | exactly one | `one+person` / `⦶⬠` one person, someone (singular) |
| ⦷ | two | exactly two | `two+side` / `⦷◧` two sides |
| ∃ | some | some, part of a set or an amount | `some+food` / `∃⊜` some food |
| ⧻ | many | many, much, a lot | `many+person` / `⧻⬠` many people |
| ⨼ | few | few, little, not much | `few+other` / `⨼◇` few things |

- "Nobody saw it" → `observe-settle: none+person-lead, other-toward`. Prefer `none` over `not` when the source negates a participant rather than the process.
- Mass and count are not distinguished. Exact numbers are octal numerals (see Numbers); `one` and `two` stay for "someone", "a pair" and other non-numeric uses.
- People in general ("people say") is bare `person` or `they`; `many+person` and `all+person` change the claim.

## Degree inside a participant

`very` and `more` also attach inside a ref, each to the element right after it: a quantifier, a process root used as a modifier, or the head. They do not count toward the compound limit.

- `very+many+person` very many people; `very+big+place` a very big place.
- `more+food` more food; `one+more+other` one more thing; `many+more+person` many more people.
- `very` must be followed by a quantifier or a process root (`very+place` is invalid). A degree prefix has no standard: for "a place bigger than this one", add a clause: `... place-toward ; more big-hold: place-lead, this+place-from`.

## Determiners

A determiner follows the quantifier, precedes the head, and does not count toward the compound limit.

| Sym | Word | Meaning | Example |
|---|---|---|---|
| ⌖ | this | this, the one here | `this+place` / `⌖⌂` here; `this+time` / `⌖⧗` now; `this+other` / `⌖◇` this |
| ≗ | same | the same | `same+person` / `≗⬠` the same person |
| ≠ | else | other, else, another | `else+other` / `≠◇` something else; `else+person` / `≠⬠` someone else |

- A determiner is not possession: `mi+place` is "my place", `this+place` is "this place".
- "The same as Y": `same` on an `as` participant takes the standard as `from`: "I did the same as you" → `make-settle: mi-lead, yu-from, same+other-as`. Anaphoric "the same" has no standard; `from` keeps its usual meaning ("the same person came from the city" → `move-settle: same+person-lead, place-from`).
- Tesh `that` is the content placeholder, never a demonstrative; the demonstrative is `this`.

## Numbers

Tesh counts in base 8. A number is a run of octal digits, most significant first, joined by `+` in word form and adjacent in symbol form. Convert decimal to octal exactly; when in doubt, run `python -m tesh number <decimal>`.

| Sym | Word | Value | Sym | Word | Value |
|---|---|---|---|---|---|
| ⡀ | nil | 0 | ⡄ | tet | 4 |
| ⡁ | mon | 1 | ⡅ | pen | 5 |
| ⡂ | duo | 2 | ⡆ | hex | 6 |
| ⡃ | tri | 3 | ⡇ | hep | 7 |

- **Count:** a number in the quantifier slot counts the head: "forty people" (octal 50) → `pen+nil+person` / `⡅⡀⬠`. A participant has a quantifier or a number, never both.
- **Value:** a number with no head is a value (a year, an amount, a score): "the year is 2026" (octal 3752) → `remain-hold: time-lead, tri+hep+pen+duo-as`.
- No leading zeros (`nil` alone is zero), at most 12 digits. Fractions, negatives and ordinals are not expressed; note the loss.
- Worked conversions: 8 = `mon+nil`, 10 = `mon+duo`, 40 = `pen+nil`, 100 = `mon+tet+tet`, 1000 = `mon+hep+pen+nil`, 2026 = `tri+hep+pen+duo`, a million = `tri+hex+tet+mon+mon+nil+nil`.

## Time participants

Times are `through` participants headed by `time`:

| Source | Tesh |
|---|---|
| at some time, once upon a time | `time-through` |
| now | `this+time-through` |
| at the same time | `same+time-through` |
| in one moment | `one+time-through` |
| a long time | `big+time-through` (very long: `very+big+time-through`) |
| a short time | `small+time-through` |
| for some time | `some+time-through` |

Repetition ("once", "twice", "again") stays with the `echo` current and the `return` operator; `one+time` never means "once". A single event is `settle`: "I saw you once" → `observe-settle: mi-lead, yu-toward`. Years are number values: "in 2026" → `time-through` with the clause, or `remain-hold: time-lead, tri+hep+pen+duo-as`. Clock times ("at nine") are not expressed; note the loss.

## Lexicon (pilot-0.4)

| Sym | Word | Class | Covers |
|---|---|---|---|
| ⟷ | relate | process | relate, connect, love, belong, meet, depend, constitute mutually |
| ◎ | observe | process | see, watch, attend, notice, know by looking |
| ⊛ | think | process | think, believe, model, understand, remember, dream |
| ⌇ | speak | process | say, tell, write, sing, ask, emit any signal |
| ⌓ | listen | process | hear, read, receive, accept |
| △ | make | process | make, build, cause, do, constitute, bring into being |
| ⤳ | move | process | go, come, travel, carry, change, become different |
| ▁ | rest | process | rest, sleep, wait, stop, sit, tire |
| ⊔ | open | process | open, allow, admit, let in, reveal |
| ⊓ | close | process | close, refuse, seal, shut, hide |
| ⋔ | grow | process | grow, increase, learn, branch |
| ⫽ | break | process | break, divide, lose, fail, separate |
| ∎ | remain | process | remain, exist, persist, be there, be |
| ∿ | feel | process | feel, sense, emotion, mood, fear, joy, pain as felt |
| ⟡ | want | process | want, wish, need, desire, hope, intend |
| ◉ | know | process | know, be sure, recognize, understand fully |
| ⊕ | give | process | give, offer, pass, pay, send, lend |
| ⊖ | take | process | take, have, own, keep, steal, catch |
| ⨯ | hurt | process | hurt, harm, injure, ache, suffer, damage |
| ⊘ | end | process | end, die, cease, finish, stop for good |
| ⋒ | care | process | care, help, tend, protect, heal, nurse |
| ⋐ | eat | process | eat, drink, consume, feed, take in |
| ⋎ | choose | process | choose, decide, select, elect, prefer |
| ⧓ | oppose | process | oppose, fight, argue, resist, compete, conflict |
| ⟐ | play | process | play, game, joke, pretend, explore for joy |
| ⌁ | happen | process | happen, occur, take place, befall |
| ≬ | live | process | live, be alive, dwell (of a living being) |
| ⩓ | good | process | good, well, fine, morally right |
| ⩔ | bad | process | bad, badly, wrong (morally), not as it should be |
| ▰ | big | process | big, large, great in size or amount |
| ▱ | small | process | small, little in size |
| ⊨ | true | process | true, correct, right (of what is said or thought) |
| ⌃ | above | process | be above, over, on top of |
| ⌄ | below | process | be below, under, beneath |
| ⊶ | near | process | be near, close to |
| ⊷ | far | process | be far, distant from |
| ◙ | inside | process | be inside, within, enclosed by |
| ⊺ | touch | process | touch, be in contact with |
| ⫪ | govern | process | govern, rule, administer, legislate, decide for others |
| ⌮ | guide | process | guide, lead, head, direct, steer |
| ⚑ | win | process | win, succeed, defeat, prevail |
| ⋕ | judge | process | judge, rule on, sentence, assess, find guilty |
| ⌆ | cold | process | cold, cool, freezing, frozen, ice |
| ✶ | light | entity | light, signal, idea, meaning, sun |
| ≋ | water | entity | water, flow, liquid, sea, rain |
| ▤ | ground | entity | ground, earth, land, world, substrate |
| ⁂ | pattern | entity | pattern, structure, language, code, rule, system |
| ⬭ | body | entity | body, organism, vessel, object, device |
| ⧗ | time | entity | time, day, moment, age, duration, history |
| ◇ | other | entity | the other, something, thing, anything not self; also "what" in questions |
| ⬠ | person | entity | person, human, someone, people, individual |
| ∽ | air | entity | air, wind, breath, sky, atmosphere |
| ⟁ | heat | entity | heat, fire, warmth, fever, energy; cold is not heat |
| ⊜ | food | entity | food, meal, bread, nourishment, fuel |
| ⌂ | place | entity | place, home, house, room, city, location, dwelling |
| ⟟ | plant | entity | plant, tree, flower, seed, forest, grass |
| ⊗ | value | entity | value, money, worth, price, debt, wealth |
| ⬟ | animal | entity | animal, creature, bird, beast, fish |
| ◧ | side | entity | side, one side, edge |
| ⟓ | part | entity | part, piece, member of a whole |
| ⌘ | kind | entity | kind, sort, type |
| ⏣ | group | entity | group, party, team, organization, crowd, tribe, coalition |

## Common compounds

Use these rather than coining a new compound for the same concept, so that one concept keeps one sound.

| Concept | Compound |
|---|---|
| government, administration | `govern+group` |
| president, ruler, governor | `govern+person` |
| leader, head of a group | `guide+person` |
| law, rule, policy | `govern+pattern` |
| institution, organization with rules | `pattern+group` |
| country, state (as a polity) | `govern+place` |
| court | `judge+group` |
| voter | `choose+person` |
| election, vote | `choose-go` with the voters as `lead` |
| worker | `make+person` |
| machine, robot | `make+body` |
| language, conversation | `speak+pattern` |
| word, words | `speak+part` |
| wound, injury | `break+body` |
| illness, disease | `hurt+body` |
| trade, exchange | `give+take` |
| war, armed conflict | `oppose+hurt` |

## Frames

How some roots take their participants:

- **happen:** the event is `lead`, the one it happens to is `witness`, a place is `through`. "Something bad happened to me" → `happen-settle: bad+other-lead, mi-witness`.
- **make as "do":** the doer is `lead`, the thing done is `as`, the one it is done to or for is `toward`. "I want to do something good for you" → `want-lean: mi-lead, that-toward ; make-lean: mi-lead, yu-toward, good+other-as`. Without an `as` participant, `make` means "make".
- **remain:** there is X → `remain-hold: X-lead`; X is in Y → `remain-hold: X-lead, Y-through`; X is Y → `remain-hold: X-lead, Y-as`. Enclosure ("inside") is the root `inside`.
- **take as "have":** "this is mine" → `take-hold: mi-lead, this+other-toward`; "the body has two sides" → `take-hold: body-lead, two+side-toward`.
- **end as "die":** the one who dies is `witness`: `end-settle: they-witness`.
- **live:** the living one is `lead`: "she lived a long time" → `live-settle: they-lead, big+time-through`.
- **want:** always `lean`, wanted or not: "I don't want anything else" → `not want-lean: mi-lead, else+other-toward`.
- **good, bad:** of a thing as a modifier (`good+person`), of a state of affairs with `that`, of someone affected with `toward` ("bad for you" → `bad-hold: X-lead, yu-toward`).
- **true:** of what is said or thought, with `that` as bearer.
- **above, below, near, far, inside, touch:** figure `lead`, ground `toward`.
- **part:** "X is part of Y" → `remain-hold: X-lead, Y+part-as`. **Words** are `speak+part`; `speak+pattern` is language.
- **kind:** `animal+kind` a kind of animal; `this+kind` this kind. With a quantifier or determiner before `kind` and a root after it, the ref is "X of that kind": `this+kind+person` someone of this kind, `many+kind+other` things of many kinds. Bare `kind+X` is "an X of some kind".

The lexicon is deliberately small. Map each concept to its nearest root by function, not by surface word. "Love" is a sustained relation: `relate-hold`. "Forget" is a thought ending: `think-fade`.

## Compounds

When one root is not enough, combine roots with `+` (word form) or by adjacency (symbol form). The **last element is the head**; earlier elements modify it. Process and entity roots may both be heads or modifiers.

- `observe+relate` / `◎⟷`: a relation made of observing: attention.
- `speak+pattern` / `⌇⁂`: a pattern of speaking: language, conversation.
- `think+break` / `⊛⫽`: a broken thought: a mistake.
- `light+body` / `✶⬭`: a body that is light: a star, a screen.

**Derived nouns.**
- One who does X: `X+body` / `X⬭`. `think+body` is a mind or an agent; `observe+body` is an observer.
- What X is done to: `X+other` / `X◇`. `observe+other` is the observed.

A compound may also narrow a root whose plain form would be ambiguous in context: "do you think the machine dreams" uses `rest+think` for dreaming so it does not repeat the main `think`. `make+body` (a made body) is a machine.

Compounds are free; coin them whenever needed. Keep them to three elements or fewer. Record each non-obvious compound in `Notes:` with a short gloss.

## Translation procedure

1. **Preserve the claim.** Determine what is asserted, who is responsible, and what is negated. This is the only thing that must survive.
2. **Find the processes.** Each verb, and each state hidden in a noun or adjective, is a candidate process. One sentence often becomes two or three clauses.
3. **Map each process to a root or compound.**
4. **Choose a current** by the shape of the process.
5. **Assign participants and roles.** Use pronouns for persons in the conversation; use roots or compounds for everything else.
6. **Remove copulas.** "X is Y" becomes `remain-hold: X-lead, Y-as`, or a better process if one fits ("the sky is bright" → `light-hold: air-through`).
7. **Express possession.**
   - By default the possessor is a `through` participant. "My body hurts" → `hurt-go: mi-through, body-witness`.
   - If the clause already has another `through` participant, or more than one possessed thing, attach possessors by compound instead. Pronouns count toward the three-element limit. "Your words opened something in me" → `open-settle: yu+speak+other-lead, mi-through, other-toward`. "My house is not your house" → `not remain-hold: mi+ground-lead, yu+ground-as`.
8. **Split complex sentences** into clauses joined by links (see Links).
   - **Content clauses** ("that…", "what…", reported speech): the content is a `that` participant; the content clause follows directly. "I think that you are listening" → `think-hold: mi-lead, that-toward ; listen-go: yu-lead`. Belief and knowledge are stable states: `hold`.
   - **Coreference:** to refer back to an earlier participant, repeat its ref exactly. "We built the language and it grows" → `... pattern-toward ; grow-bud: pattern-lead`. There are no indices.
   - **Relative clauses** ("the language we made") use coreference: the main clause first, then the relative clause repeating the shared ref.
   - **Connectives** ("when", "if", "because", "but", "so") become links. "When time passes, everything fades" → `move-go: time-lead cond remain-fade: all+other-witness`.
9. **Adverbials.** Places are `through` participants. Times and durations are `time` participants (see Time participants); clock times are not expressed. Quantities are quantifiers; exact numbers are octal numerals (see Numbers).
10. **Proper names.** Persons are `they` (`◑`); places and things take the closest entity root. Name the person or place in `Notes:`. Names are not spoken.
11. **Check agency.** Every source of a process is `lead`, everything that only undergoes it is `witness` or `toward`, and nothing has been made more passive or more active than the source.
12. **Write the word form, then transcribe it to symbol form,** and confirm both say the same thing and are valid against the grammar.
13. **Write Notes** for what was lost, compounds coined, reading choices, coin proposals, and provisional rules used.

## Coin proposals

Prefer a compound. Propose a new base root only when no compound of three elements or fewer carries the **core** meaning (not merely a nuance). Also propose one when the best compound is a stretch: it uses a root for a sense far outside that root's Covers, or the same compound already stands for an unrelated concept in this translation or a common one (`relate+other` cannot be both glue and money). Use the closest compound in the meantime and add the proposal to `Notes:` as `coin: <gloss> | class: process or entity | closest: <compound> | why: <one line>`. Never invent a new symbol yourself; new base roots are added by researchers.

## Questions and imperatives (provisional)

These rules are not yet in the spec. Mark their use in `Notes:` as `provisional: <rule>`.

- **Questions.** End the sentence with ` ?`. Yes/no questions need nothing else. In wh-questions the questioned participant becomes `other` in its role: "What do you see?" → `observe-go: yu-lead, other-toward ?`. "Where" is `toward` for a destination ("where did you go") and `through` for a location ("where are you").
- **Imperatives.** End with ` !`. The addressee takes the role the process gives it: `lead` for acts ("come", "remember"), `witness` for what happens to them ("don't forget" → `not think-fade: other-toward, yu-witness !`).

## Examples

**English:** I am thinking with you.
```
Symbol: ⊛→ : ●▸ ○∥
Word:   think-go: mi-lead, yu-with
```

**German:** Ich habe es nicht gesehen. ("I did not see it.")
```
Symbol: ¬◎↘ : ●▸ ◇⇀
Word:   not observe-settle: mi-lead, other-toward
```
**Spanish:** La luz se apaga. ("The light is going out.")
```
Symbol: ✶↓
Word:   light-fade
```
Notes:
- reflexive "se" dropped; the light is not a source of its own ending, so no lead

**Japanese:** 私たちは互いを見ている。 ("We are watching each other.")
```
Symbol: ◎→ : ●⋈ ○⋈
Word:   observe-go: mi-between, yu-between
```
Notes:
- reciprocal rendered as between; inclusive we assumed

**English:** My body remembers the sea.
```
Symbol: ⊛↺ : ⬭▸ ●⊂ ≋⇀
Word:   think-echo: body-lead, mi-through, water-toward
```
Notes:
- "my" expressed as mi-through; remembering as recurring thought, coming from the body

**English:** The agent forgot what it was asked.
```
Symbol: ⊛↓ : ⋯⇀ ⊛⬭◌ ; ⌇↘ : ⊛⬭⇀
Word:   think-fade: that-toward, think+body-witness ; speak-settle: think+body-toward
```
Notes:
- compound think+body = agent
- forgetting happens to the agent, so witness
- content clause: that-toward, followed by the clause it refers to

**Spanish:** Mi casa no es tu casa.
```
Symbol: ¬∎⊡ : ●⌂▸ ○⌂⧉
Word:   not remain-hold: mi+place-lead, yu+place-as
```
Notes:
- two possessions in one clause, so possessors attached by compound
- idiomatic contrast with "mi casa es su casa" lost

**Korean:** 시간이 지나면 모든 것이 사라진다. ("When time passes, everything disappears.")
```
Symbol: ⤳→ : ⧗▸ ⇒ ∎↓ : ∀◇◌
Word:   move-go: time-lead cond remain-fade: all+other-witness
```
Notes:
- "-면" (when, if) rendered as cond; disappearing as existence fading

**English:** I came back, but nobody was there.
```
Symbol: ↩⤳↘ : ●▸ ⊥ ∎↘ : ∅⬠▸ ⌂⊂
Word:   return move-settle: mi-lead but remain-settle: none+person-lead, place-through
```
Notes:
- "there" rendered as place-through

**German:** Kannst du mich hören?
```
Symbol: ⟠⌓→ : ○▸ ●⇀ ?
Word:   can listen-go: yu-lead, mi-toward ?
```
Notes:
- provisional: yes/no question

## Constraints

- Use only symbols from the tables above. Never substitute lookalike characters (for example `≡` for `⊡`, or `⟶` for `→`). Pairs that are easy to confuse: `≬` live and `⋈` between; `◙` inside and `◎` observe; `▰` big and `▱` small; `⦶` one and `⦷` two; `⊸` about and `⊶` `⊷` near, far; `⊨` true and `⊢`. Tesh symbols are stable under Unicode NFKC normalization; never replace them with digits or ASCII.
- Spacing in symbol form is exact: ` : ` after the current, one space between participants, a link with one space on each side between clauses, ` . ` between sentences, ` ?` or ` !` at the end of a sentence. No other spaces.
- Do not translate back into the source language unless asked.
- If the input is already Tesh (either form), validate it, output both forms, and note any errors.
