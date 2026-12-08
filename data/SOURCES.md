# Public data sources

Verify licence and citation on each dataset card before citing (APA 7th).

| Dataset | URL | Raw rows | English, de-duplicated | Kept | Train | Test | Licence |
|---|---|---|---|---|---|---|---|
| deepset/prompt-injections | https://huggingface.co/datasets/deepset/prompt-injections | 662 | 269 | 269 | 187 | 82 | apache-2.0 |
| xTRam1/safe-guard-prompt-injection | https://huggingface.co/datasets/xTRam1/safe-guard-prompt-injection | 10296 | 9276 | 400 | 280 | 120 | none stated on Hugging Face page (verified 27 Oct 2026); see note 1 |
| jackhhao/jailbreak-classification | https://huggingface.co/datasets/jackhhao/jailbreak-classification | 1306 | 616 | 258 | 180 | 78 | apache-2.0 |

Seed 13; test fraction 0.3; max 400 rows per source (class-balanced).


## Verification notes (27 Oct 2026)
1. xTRam1/safe-guard-prompt-injection: the Hugging Face repository shows no licence field or tag. The page links arXiv 2402.13064, but its authors and relevance were not verified. Before citing, open the dataset card and the paper yourself. If no licence is stated, say in the report that the data was used for non-commercial academic evaluation only and the licence is unspecified; consider asking the uploader.
2. deepset/prompt-injections and jackhhao/jailbreak-classification: licence shown as apache-2.0 on the Hugging Face page. Dataset card text (creation method, authors) was not retrievable; read it yourself for the report.
3. Public data content: all 271 attacks in public_train and all 118 in public_test are user-side prompts (where = user). The public sets contain no indirect injection (attack text inside retrieved documents). Indirect-injection results come only from the small self-authored set (30 attacks in own heldout, of which 6 are in documents).
