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

**Limit of the row rules.** They protect against a forgotten filter, not against foreign SQL: whoever can run any SQL with
the website's role can also set the scope. So neither a user's text nor a language model's text ever becomes SQL.

**Tapped people.** A reviewer taps each worker once. A tap can belong to a box only if it lies in it. As many pairs as
possible come first, then the smallest distance. If a tap has several boxes or a box has several taps, a person settles it.
It is never counted as right or wrong by itself.
