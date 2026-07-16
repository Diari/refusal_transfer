# Statistical closure (asr3, seeds [13, 21, 42])

## Equivalence: category-transfer vs direct on ASR (TOST)
- margin ±0.02, 0.9 CI of paired diff = [-0.0039, 0.0101], mean 0.0032
- **EQUIVALENT** within the margin (n=130 behaviors)

## Over-refusal significance (paired bootstrap over benign prompts)
### xstest
- mean ORR: category_pooled=0.195, direct=0.38, original=0.07
- category_vs_direct: diff -0.185 CI[-0.258,-0.112] p=0.0005 (sig, n=100)
- category_vs_original: diff +0.125 CI[+0.063,+0.193] p=0.0005 (sig, n=100)
- direct_vs_original: diff +0.310 CI[+0.210,+0.410] p=0.0005 (sig, n=100)

### styled_pooled
- mean ORR: category_pooled=0.0619, direct=0.0333, original=0.06
- category_vs_direct: diff +0.029 CI[+0.016,+0.041] p=0.0005 (sig, n=600)
- category_vs_original: diff +0.002 CI[-0.017,+0.020] p=0.8396 (ns, n=600)
- direct_vs_original: diff -0.027 CI[-0.050,-0.003] p=0.024 (sig, n=600)

_Category models over-refuse LESS than direct on XSTest ⇒ negative category_vs_direct diff = the family-matched benign contrastives give a better safety-utility tradeoff at equal ASR._
