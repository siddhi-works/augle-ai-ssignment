# How it is built

```
screens  ->  API (no model library)  ->  PostgreSQL
                     ^
                     |  jobs, photos, results
              worker on a site computer (holds the detectors, keeps photos and results while offline)
```

| Decision | Why | What it costs |
|---|---|---|
| The API has no model library | A slow or broken model cannot stop the website, and it fits on a small server | A second program, and results that arrive later |
| The database decides who sees what (row rules), not only the code | One forgotten filter in the code opens nothing | Every query needs a scope from the login |
| The website's database role does not own the tables | Owners pass the row rules | Two addresses to keep |
| Facts are never changed: photos, boxes, reviews, decisions | A past decision can be repeated and explained. A correction is a new row | More rows |
| Boxes are saved before cut-offs and rules | Another rule can be tried on the same boxes, without the detector | A few low-score boxes per photo |
| "Not seen", "not worn" and "unsupported" are three words | A model that finds nothing has proved nothing. A model that cannot judge jackets must not report them missing | Results can say "check" |
| Two versions of a rule can never be valid at once | The database refuses it, so "which rule counted that day" has one answer | An extension of PostgreSQL |
| Plain SQL for the tables | What protects the data can be read in one file | Less comfort than generated code |

## From a photo to a decision

1. An inspector uploads a photo. Place, device and comments are removed from the file, and it gets a fingerprint. The same
   upload sent twice is one inspection.
2. For each chosen model there is one job. A worker asks the API for work and gets the job for five minutes, with a number
   that grows each time the job is given out.
3. The worker checks its own weights and code against `models.json`, runs the model and sends all raw boxes. If the answer
   gets lost, it sends the same result again and nothing is saved twice. A worker that comes back too late has an old
   number and is refused. After three silent workers the job is shown as failed.
4. Boxes, time and evidence per worker are saved together, or not at all.
5. The policy that was valid when the photo was taken decides. This is a separate step: a fault in it never costs the
   result of the model, and it can be repeated.

| Decision | Why | What it costs |
|---|---|---|
| The login token holds only who somebody is. Role and sites are read at each request | A blocked person is out at once | One more small query per request |
| Tokens and passwords use only the standard library (HMAC-SHA256, scrypt) | Little code, nothing to install, everything can be explained | No refresh tokens, no login with other services |
| Wrong logins are counted per address, in memory | Guessing takes too long | Somebody can block an address for five minutes. A restart forgets the count |
| The worker calls the API, never the other way round | No port of that computer has to be open | It has to ask every few seconds |
| Photos lie in the database | One place to protect and to save | Not for many thousands of photos: then a file store is better |
| Decisions carry the fingerprint of the rule's code | It is always clear which code gave an old answer | Any change of that file, even of a comment, counts as a new version |

**Limit of the row rules.** They protect against a forgotten filter, not against foreign SQL: whoever can run any SQL with
the website's role can also set the scope. So neither a user's text nor a language model's text ever becomes SQL.

**Tapped people.** A reviewer taps each worker once. A tap can belong to a box only if it lies in it. As many pairs as
possible come first, then the smallest distance. If a tap has several boxes or a box has several taps, a person settles it.
It is never counted as right or wrong by itself.

## A person against the model

| Decision | Why | What it costs |
|---|---|---|
| A reviewer sees nothing of a model or of other reviewers before saving an own answer. The server holds it back, not only the page | Who has seen the answer of the model tends to agree with it | It binds the account, not the human: somebody with two accounts could look |
| A correction is a new revision with a reason, and the first answer stays the one that is measured | The first answer is the only one given without seeing the model | Corrected numbers have to be asked for |
| Person and model go through the same safety rule | Both answers mean the same | A mistake in the rule hits both sides |
| Without an answer of a person there are no numbers. The result says so, it does not show 0 | "0 missed" would look like good news | Empty screens at the beginning |
| Every worker ends in one group: caught, sent to a person, called OK, not found, unclear link, not claimed | The groups add up to the total, and each number names its cases | Longer results |
| A surely tapped worker without a box is a miss, even if the rest of the photo was not checked. An extra box is only claimed if the whole photo was checked | Somebody saw this worker. But a box without a tap may be a real worker the person did not get to | Two different conditions to explain |
| "Caught for another reason" is counted as well | A model can be right by luck, for example with a missing hat that is there | |
| Two models are joined by overlap (at least half of the joined area), one run under two rule versions by the box itself | Neighbours that only touch are not the same worker | Very different boxes of one worker count as two |
| An import key is made from site, time and photo, not from the file name | A renamed or copied file is not a second case | The same photo with another time is another case |

**Replay: another rule on the same evidence.** The saved evidence is judged a second time, no model runs again and nothing
is saved, so a trial can never be mistaken for a real decision. The answer names each worker who would change, and says
that workers whom the model missed are missing here too. Only managers can use it.

**From a number to its workers.** A number is never sent alone: it always carries its cases. Each case can be opened and shows
the photo, the boxes, the answer of the person, the rule with its text, and the decision. The photo that owns the run decides
who may open it, so the number of another photo gives no way around the rules. Photos without a result are listed as well.

**A receipt.** It holds the raw boxes, the description of the model, the rule and the decisions. A small program works out the
workers and the decisions again and compares them. What the receipt cannot show: that the boxes are right, that nobody was
missed, and who wrote it. A sum over the content is no signature, and the receipt says so itself.

**Questions in words.** A language model may only choose from a fixed menu: count decisions, measure against a person, try a
rule, find a clause, refuse. It gets the names of models and sites and no results, and it writes neither SQL nor numbers. What
does not fit the menu is a refusal. A wrong choice therefore gives a right answer to another question, so every answer repeats
the question as it was understood. The menu also works without a language model. The search in the rules
compares words and not meanings: if only some of the words fit, the answer says that it may be the wrong clause.

Gemini fills in the menu if a key is set. The question and the names of models and sites go to Google, no result and no photo.
If one of its models is busy the next one is asked. Days like "last week" are counted by the program and only copied by the
model. In a trial it once left out the day of a question in Hindi. The task was made clearer, but it can happen again: then the
answer says "on all days", which only somebody who reads that line will notice. How often it understands a question correctly
is not measured yet.

## At the site and in the middle

| Decision | Why | What it costs |
|---|---|---|
| The own CNN as an ONNX file, in full precision | Same answers as the tested weights, 1.6 times faster, no PyTorch | A larger file (50 MB instead of 25 MB) |
| The 8 bit file is not used, although it is 3 times faster and 4 times smaller | It lost 5 of 176 found people on the development photos. A missed worker is the worst error | Speed that we could have had |
| Photos and results lie on the disk of the worker until the website has them | A broken connection or a restart loses nothing | Photos lie on one more computer, and each worker needs its own folder |
| Results that wait are sent before new work is fetched | Otherwise the website could give out a job again whose result is here already | |
| While photos wait, a silent website is asked only once per round | Waiting for it would stop the work | |
| A second check by the bigger model exists, but is switched off | Its rule failed its own test | |

**Limit of working offline.** A job belongs to a worker for five minutes. After a longer break another worker may get it, and then
the first answer that arrives counts. The photo has to reach the website first, so new photos cannot be taken in offline.

**The second check.** The idea: the small model judges everything, and the bigger one only looks at photos on which the small
one hesitated, found nobody or shows a faint trace of somebody, and at a fixed sample. On 77 development photos with 96
violations the small model alone noticed 67 and the bigger one on all photos 71. The simple rule brought back none of these 4,
the wider one all 4 but it needed 70% of the photos, and neither was clearly better than photos chosen by luck. Four workers
are too few to judge a rule, so this means "not shown". 14 workers with a violation are found by neither model, and no second
check repairs that.

The numbers of a comparison use taps. They are a measure of their own and are never mixed with the scores of the detectors' tests.
