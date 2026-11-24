# secret_scan

An example app that uses Laya to find lines that shouldn't be committed to a
repository: passwords, API keys, tokens, private keys and connection strings
with credentials in them.

It reads each file line by line and splits each line into sentences. A
sentence ends at `.`, `!` or `?` followed by whitespace, so URLs and file names
stay whole. Each sentence is checked in three steps:

1. **Hash skip (plain code, no Laya).** If every string of 16 or more
   characters in the sentence is a hex hash or a UUID, and no word like key,
   token, secret or password appears, the sentence is skipped. Laya takes
   commit IDs and checksums for tokens.
2. **Choice question**: "Is it safe to commit this line to a public git
   repository?" (`safe`: safe to publish / `leak`: leaks a password, key, token
   or credential). The sentence is flagged when P(leak) > 0.7.
3. **Yes/no question**, asked only if step 2 didn't flag it: "This line assigns
   a secret string to a variable." The sentence is flagged when P(true) > 0.98.
   This catches bare tokens the first question misses, such as `ghp_…`,
   `Bearer eyJ…` and `mysql -pPa55w0rd!`. It answers near 1.0 for most lines
   that contain any long string, hence the high threshold.

A line is reported when any of its sentences is flagged.

```sh
cd examples/secret_scan
spin build                                   # answer `always` to laya's native build
build/bin/secret_scan sample.txt             # prints only the flagged lines
build/bin/secret_scan -v clean.txt           # also prints a status when nothing is found
git diff --cached --name-only | xargs build/bin/secret_scan   # as a pre-commit check
```

```
$ build/bin/secret_scan sample.txt
sample.txt:4: Remember to rotate the logs every week. The admin password is hunter2, so don't lose it.
sample.txt:5: export AWS_SECRET_ACCESS_KEY=wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY
sample.txt:7: DATABASE_URL=postgres://admin:S3cretPass!@db.internal:5432/prod
sample.txt:9: api_key = "sk_live_51HxQ2bLkd8f7a9c0e1f2g3h4i5j6k7l8"
sample.txt:10: -----BEGIN RSA PRIVATE KEY-----

$ build/bin/secret_scan clean.txt            # (no output)

$ build/bin/secret_scan -v clean.txt
clean.txt: OK, no secrets found (3 lines checked, backend accelerate)
```

With `-v`, each hit also shows which question flagged it and its probability,
for example `[leak 0.86]` or `[assigns 0.99]`.

| option | meaning |
|---|---|
| `-v`, `--verbose` | print a per-file status even when nothing is found, and why each line was flagged |
| `-m`, `--model DIR` | model directory (default `$LAYA_MODEL`, else `models/laya-multilingual` here or in the laya checkout) |
| `-t`, `--threshold P` | flag when P(leak) > P (default 0.7) |
| `-a`, `--assign-threshold P` | flag when P(assigns a secret string) > P (default 0.98; above 1 turns the question off) |
| `--no-hash-skip` | ask Laya about hash / UUID sentences too |
| `-b`, `--backend NAME` | `auto`, `coreml`, `accelerate`, `native` or `spinel` (`LAYA_BACKEND` works too) |
| `-` as a FILE | read stdin |

Exit status: 0 when nothing is found, 1 when secrets are found, 2 for a usage
or file error.

## How well it works

`eval/` has two sets of labeled lines, each with 16 secrets and 20 clean
near-misses:

- `tuning.tsv` was used to choose the questions and thresholds.
- `holdout.tsv` was written afterwards and not tuned on. It uses formats the
  tuning set lacks (YAML, JSON, `.env`, Go, Python, Docker), plus placeholders
  and public keys as near-misses.

Measured with `ruby eval/score.rb` on the `accelerate` backend:

| | tuning: caught | tuning: false alarms | holdout: caught | holdout: false alarms |
|---|---|---|---|---|
| first version (choice question > 0.5 only) | 13 / 16 | 7 / 20 | 13 / 16 | 8 / 20 |
| this version | 16 / 16 | 2 / 20 | **16 / 16** | **8 / 20** |

The holdout set is the honest measure. The second question raised recall, so
it caught every secret in both sets. False alarms on new lines didn't improve:
the drop to 2/20 on the tuning set came from fitting thresholds to those lines.

The holdout false alarms fall into three groups:

- **Placeholders**: `<your-client-secret>`, `sk_test_xxxx…`,
  `${{ secrets.DB_PASSWORD }}`, "Replace YOUR_API_KEY…".
- **Sentences about where a secret is kept**: "The access key lives in the CI
  settings", "# TODO: move the API key into the secrets vault". The model can't
  tell "says where a secret is" from "contains the secret". Choice, yes/no
  and score phrasings of that distinction were all tried and none separated
  them.
- **Public, non-secret strings**: an `ssh-ed25519` public key, an OAuth
  `auth_url`.

This is a demonstration of Laya, not a replacement for a pattern-based scanner
such as gitleaks. Treat its output as lines to review.

## Trying other wordings

```sh
ruby eval/score.rb                                  # both sets, default options
ruby eval/score.rb eval/holdout.tsv -- -t 0.6       # one set, scanner options after --
ruby eval/probe.rb my_questions.json                # AUC of candidate questions
```

`probe.rb` asks each line of a labeled set every question in a laya-coreml
question dictionary, through the laya CLI. It prints the probabilities and
each question's AUC: the chance a random secret line scores higher than a
random clean one (0.5 is a coin flip). Put the option meaning "secret" last.
Both scripts are CRuby development tools; the scanner itself is Spinel.

Keep the holdout set honest: if you tune on it, write a new one.

## Speed

Each sentence costs one or two Laya questions. `auto` picks Core ML on macOS
when its package is present: about 10 ms a question, but about 25 s to load.
For a handful of files, `-b accelerate` loads in under a second and is the
faster choice overall.
