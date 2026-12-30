# How it is built

```
screens  ->  API (no model library)  ->  PostgreSQL
                     ^
                     |  jobs, photos, results
              worker on a site computer (holds the detectors)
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
