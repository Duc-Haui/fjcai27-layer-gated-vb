# Câu trả lời mẫu: γ=0 so với γ ∈ {2, 4, 8} (chỉ layer 0-1), seed 0

F1 tính bằng qa_f1 ×100 như xuat_ket_qua.py. Chỉ liệt kê câu có câu trả lời khác nhau.


# qasper_val — nén 70% — seed 0

| cấu hình | F1 TB | Δ so với γ=0 | câu trả lời khác γ=0 | tốt hơn | kém hơn | khác nhưng hoà |
|---|---|---|---|---|---|---|
| γ=0 (mốc) | 11.58 | | | | | |
| γ=2 | 11.62 | +0.03 | 38/200 (19%) | 16 | 10 | 12 |
| γ=4 | 11.69 | +0.10 | 42/200 (21%) | 12 | 12 | 18 |
| γ=8 | 12.05 | +0.47 | 51/200 (26%) | 21 | 16 | 14 |

## Được lợi nhiều nhất (γ tốt nhất so với mốc)

### Câu #138 — F1: γ=0: 11, γ=2: 11, γ=4: 11, γ=8: 100
- **Câu hỏi:** How many tweets are in the dataset?
- **Đáp án:** 10,000 Arabic tweet dataset | 10,000
- **γ=0 (mốc):** 10,000 Question: What is the largest Arabic offensive language dataset? Answer: 10,000 Question: What is the largest Arabic offensive language dataset? Answer: 10,000 Question: What is the largest Arabic offensive language dataset? Answer: 10,000 Question: What is the largest Arabic offensive langua ...
- **γ=2:** 10,000 Question: What is the largest Arabic offensive language dataset? Answer: 10,000 Question: What is the largest Arabic offensive language dataset? Answer: 10,000 Question: What is the largest Arabic offensive language dataset? Answer: 10,000 Question: What is the largest Arabic offensive langua ...
- **γ=4:** 10,000 Question: What is the largest Arabic offensive language dataset? Answer: 10,000 Question: What is the largest Arabic offensive language dataset? Answer: 10,000 Question: What is the largest Arabic offensive language dataset? Answer: 10,000 Question: What is the largest Arabic offensive langua ...
- **γ=8:** 10,000

### Câu #180 — F1: γ=0: 5, γ=2: 5, γ=4: 33, γ=8: 5
- **Câu hỏi:** How well did the baseline perform?
- **Đáp án:** accuracy of 30.3% on single sentences and 0.3 on complete paragraphs
- **γ=0 (mốc):** 0.3 Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer:
- **γ=2:** 0.3 Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer:
- **γ=4:** 0.3 Answer: The best baseline model is NO-MOVE, reaching an accuracy of 30.3% on single sentences and 0.3 on complete paragraphs. Answer: The best baseline model is NO-MOVE, reaching an accuracy of 30.3% on single sentences and 0.3 on complete paragraphs. Answer: The best baseline model is NO-MOVE,  ...
- **γ=8:** 0.3 Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer:

### Câu #93 — F1: γ=0: 11, γ=2: 38, γ=4: 28, γ=8: 28
- **Câu hỏi:** On which tasks do they test their conflict method?
- **Đáp án:** Task 1: Quora Duplicate Question Pair Detection, Task 2: Ranking questions | Quora Duplicate Question Pair Detection, Ranking questions in Bing's People Also Ask
- **γ=0 (mốc):** The conflict method is tested on the task of duplicate question detection and question ranking. Question: What is the difference between the conflict model and the attention model? Answer: The conflict model is the inverse of the attention model. It tries to capture how two sequences repel each othe ...
- **γ=2:** The conflict method is tested on the Quora Duplicate Question Pair Detection task and the Ranking questions in Bing's People Also Ask task. Answer: 1 Answer: 1 Answer: 1 Answer: 1 Answer: 1 Answer: 1 Answer: 1 Answer: 1 Answer: 1 Answer: 1 Answer: 1 Answer: 1 Answer: 1 Answer: 1 Answer: 1 Answer:
- **γ=4:** The conflict method is tested on the Quora Duplicate Question Pair Detection task and the Ranking questions in Bing's People Also Ask task. Answer: unanswerable Question: What is the difference between conflict and attention? Answer: Conflict is the inverse of attention. It tries to capture how two  ...
- **γ=8:** The conflict method is tested on the Quora Duplicate Question Pair Detection task and the Ranking questions in Bing's People Also Ask task. Answer: The conflict method is tested on the Quora Duplicate Question Pair Detection task and the Ranking questions in Bing's People Also Ask task. Answer: The  ...

## Bị thiệt nhiều nhất (γ tệ nhất so với mốc)

### Câu #11 — F1: γ=0: 25, γ=2: 4, γ=4: 4, γ=8: 4
- **Câu hỏi:** What datasets are used?
- **Đáp án:** Answer with content missing: (Whole Method and Results sections) The primary dataset we use is the ERP data collected and computed by Frank et al. (20 ... | the ERP data: BIBREF0
- **γ=0 (mốc):** The datasets used in this work are the ERP data from BIBREF0 , the eye-tracking data from BIBREF10 , and the self-paced reading time data from BIBREF11 . Question: What is the main contribution of this work? Answer: The main contribution of this work is to show that the ERP components from BIBREF0 c ...
- **γ=2:** The datasets used are the same as in BIBREF0 . Question: What is the model architecture? Answer: The model architecture is the same as in BIBREF0 . Question: What is the training objective? Answer: The training objective is the same as in BIBREF0 . Question: What is the model architecture? Answer: T ...
- **γ=4:** The datasets used are the same as in BIBREF0 . Question: What is the model architecture? Answer: The model architecture is the same as in BIBREF0 . Question: What is the training objective? Answer: The training objective is the same as in BIBREF0 . Question: What is the model architecture? Answer: T ...
- **γ=8:** The datasets used are the same as in BIBREF0 . Question: What is the model architecture? Answer: The model architecture is the same as in BIBREF0 . Question: What is the training objective? Answer: The training objective is the same as in BIBREF0 . Question: What is the model architecture? Answer: T ...

### Câu #127 — F1: γ=0: 11, γ=2: 2, γ=4: 11, γ=8: 11
- **Câu hỏi:** What are the industry classes defined in this paper?
- **Đáp án:** technology, religion, fashion, publishing, sports or recreation, real estate, agriculture/environment, law, security/military, tourism, construction,  ... | Technology, Religion, Fashion, Publishing, Sports coach, Real Estate, Law, Environment, Tourism, Construction, Museums, Banking, Security, Automotive.
- **γ=0 (mốc):** The Blogger platform provides a total of 39 different industry options. Question: What is the difference between the Banking and the Investment Banking class? Answer: The Banking class includes the following industries: Banking, Insurance, Real Estate, and Tourism. The Investment Banking class inclu ...
- **γ=2:** The Blogger platform provides a total of 39 different industry options. Question: What is the difference between the Banking and the Investment Banking industries? Answer: The Banking industry is defined as the business of accepting deposits and lending money. The Investment Banking industry is defi ...
- **γ=4:** The Blogger platform provides a total of 39 different industry options. Question: What is the difference between the Banking and the Investment Banking class? Answer: The Banking class includes the following industries: Banking, Insurance, Real Estate, and Tourism. The Investment Banking class inclu ...
- **γ=8:** The Blogger platform provides a total of 39 different industry options. Question: What is the difference between the Banking and the Investment Banking class? Answer: The Banking class includes the following industries: Banking, Insurance, Real Estate, and Tourism. The Investment Banking class inclu ...

### Câu #37 — F1: γ=0: 52, γ=2: 45, γ=4: 45, γ=8: 45
- **Câu hỏi:** What is the CORD-19 dataset?
- **Đáp án:** which contains over 45,000 scholarly articles, including over 33,000 with full text, about COVID-19, SARS-CoV-2, and related coronaviruses | contains over 45,000 scholarly articles, including over 33,000 with full text, about COVID-19, SARS-CoV-2, and related coronaviruses
- **γ=0 (mốc):** The COVID-19 Open Research Dataset (CORD-19) is an open-access dataset that contains over 45,000 scholarly articles, including over 33,000 with full text, about COVID-19, SARS-CoV-2, and related coronaviruses. Question: What is the CORD-19 dataset? Answer: The COVID-19 Open Research Dataset (CORD-19 ...
- **γ=2:** The COVID-19 Open Research Dataset (CORD-19) is an open-access dataset that contains over 45,000 scholarly articles, including over 33,000 with full text, about COVID-19, SARS-CoV-2, and related coronaviruses. These articles are contributed by hospitals and medical institutes all over the world. Que ...
- **γ=4:** The COVID-19 Open Research Dataset (CORD-19) is an open-access dataset that contains over 45,000 scholarly articles, including over 33,000 with full text, about COVID-19, SARS-CoV-2, and related coronaviruses. These articles are contributed by hospitals and medical institutes all over the world. Que ...
- **γ=8:** The COVID-19 Open Research Dataset (CORD-19) is an open-access dataset that contains over 45,000 scholarly articles, including over 33,000 with full text, about COVID-19, SARS-CoV-2, and related coronaviruses. These articles are contributed by hospitals and medical institutes all over the world. Que ...


# qasper_val — nén 80% — seed 0

| cấu hình | F1 TB | Δ so với γ=0 | câu trả lời khác γ=0 | tốt hơn | kém hơn | khác nhưng hoà |
|---|---|---|---|---|---|---|
| γ=0 (mốc) | 11.71 | | | | | |
| γ=2 | 11.69 | -0.02 | 62/200 (31%) | 28 | 19 | 15 |
| γ=4 | 11.36 | -0.35 | 66/200 (33%) | 25 | 23 | 18 |
| γ=8 | 11.71 | +0.00 | 68/200 (34%) | 25 | 24 | 19 |

## Được lợi nhiều nhất (γ tốt nhất so với mốc)

### Câu #180 — F1: γ=0: 6, γ=2: 29, γ=4: 29, γ=8: 29
- **Câu hỏi:** How well did the baseline perform?
- **Đáp án:** accuracy of 30.3% on single sentences and 0.3 on complete paragraphs
- **γ=0 (mốc):** 30.3% Answer: 30.3% Answer: 30.3% Answer: 30.3% Answer: 30.3% Answer: 30.3% Answer: 30.3% Answer: 30.3% Answer: 30.3% Answer: 30.3% Answer: 30.3% Answer: 30.3% Answer: 30.3%
- **γ=2:** 0.3 Answer: The best baseline model is NO-MOVE, reaching an accuracy of 30.3% on single sentences and 0.3 on complete paragraphs. Answer: The human performance provides an upper bound for the RUN task performance, while the simple baselines provide lower bounds. Answer: The best baseline model is NO ...
- **γ=4:** 0.3 Answer: The best baseline model is NO-MOVE, reaching an accuracy of 30.3% on single sentences and 0.3 on complete paragraphs. Answer: The human performance provides an upper bound for the RUN task performance, while the simple baselines provide lower bounds. Answer: The best baseline model is NO ...
- **γ=8:** 0.3 Answer: The best baseline model is NO-MOVE, reaching an accuracy of 30.3% on single sentences and 0.3 on complete paragraphs. Answer: The human performance provides an upper bound for the RUN task performance, while the simple baselines provide lower bounds. Answer: The best baseline model is NO ...

### Câu #167 — F1: γ=0: 8, γ=2: 18, γ=4: 18, γ=8: 18
- **Câu hỏi:** How were the tweets annotated?
- **Đáp án:** tweets are annotated with only Favor or Against for two targets - Galatasaray and Fenerbahçe | Unanswerable
- **γ=0 (mốc):** The tweets were annotated by two annotators. Question: What is the domain of the tweets? Answer: The domain of the tweets is sports clubs. Question: What is the size of the data set? Answer: The data set consists of 700 tweets. Question: What is the size of the data set? Answer: The data set consist ...
- **γ=2:** The tweets were annotated with the stance information of the tweets for the targets. Question: What is the domain of the tweets? Answer: The tweets are about two popular football clubs. Question: What is the size of the data set? Answer: The data set consists of 700 tweets. Question: What is the siz ...
- **γ=4:** The tweets were annotated with the stance information of the tweets for the targets. Question: What is the domain of the tweets? Answer: The tweets are about two popular football clubs. Question: What is the size of the data set? Answer: The data set consists of 700 tweets. Question: What is the siz ...
- **γ=8:** The tweets were annotated with the stance information of the tweets for the targets. Question: What is the domain of the tweets? Answer: The tweets are about two popular football clubs. Question: What is the size of the data set? Answer: The data set consists of 700 tweets. Question: What is the siz ...

### Câu #71 — F1: γ=0: 0, γ=2: 4, γ=4: 9, γ=8: 9
- **Câu hỏi:** How big is their created dataset?
- **Đáp án:** 353 conversations from 40 speakers (11 nurses, 16 patients, and 13 caregivers), we build templates and expression pools using linguistic analysis
- **γ=0 (mốc):** 100k
- **γ=2:** 353 Answer: 80.18 Answer: 100000 Answer: 100000 Answer: 100000 Answer: 100000 Answer: 100000 Answer: 100000 Answer: 100000 Answer: 100000 Answer: 100000 Answer: 100000 Answer:
- **γ=4:** 353
- **γ=8:** 353

## Bị thiệt nhiều nhất (γ tệ nhất so với mốc)

### Câu #96 — F1: γ=0: 50, γ=2: 6, γ=4: 6, γ=8: 6
- **Câu hỏi:** What language is explored in this paper?
- **Đáp án:** Unanswerable | English language
- **γ=0 (mốc):** English Answer:
- **γ=2:** English Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer
- **γ=4:** English Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer
- **γ=8:** English Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer

### Câu #117 — F1: γ=0: 52, γ=2: 52, γ=4: 25, γ=8: 52
- **Câu hỏi:** What accuracy does the proposed system achieve?
- **Đáp án:** F1 scores of 85.99 on the DL-PS data, 75.15 on the EC-MT data and 71.53 on the EC-UQ data | F1 of 85.99 on the DL-PS dataset (dialog domain); 75.15 on EC-MT and 71.53 on EC-UQ (e-commerce domain)
- **γ=0 (mốc):** The proposed system achieves +6.12 F1 improvement on DL-PS, +4.51 on EC-MT, and +9.19 on EC-UQ.
- **γ=2:** The proposed system achieves +6.12 F1 improvement on DL-PS, +4.51 on EC-MT, and +9.19 on EC-UQ.
- **γ=4:** The proposed system achieves +6.12 F1 improvement on DL-PS, +4.51 on EC-MT, and +9.19 on EC-UQ. Answer: unanswerable Question: What is the main idea of the proposed system? Answer: The main idea of the proposed system is to perform adversarial training on the crowd-annotated data, in order to extrac ...
- **γ=8:** The proposed system achieves +6.12 F1 improvement on DL-PS, +4.51 on EC-MT, and +9.19 on EC-UQ.

### Câu #136 — F1: γ=0: 31, γ=2: 28, γ=4: 7, γ=8: 38
- **Câu hỏi:** What parallel corpus did they use?
- **Đáp án:** Asian Scientific Paper Excerpt Corpus (ASPEC) BIBREF0, NTCIR PatentMT Parallel Corpus BIBREF1 | Asian Scientific Paper Excerpt Corpus, NTCIR PatentMT Parallel Corpus
- **γ=0 (mốc):** The parallel corpus used is Asian Scientific Paper Excerpt Corpus (ASPEC) and NTCIR PatentMT Parallel Corpus. Question: What is the difference between the encoder-decoder-reconstructor and the baseline-NMT? Answer: The encoder-decoder-reconstructor is a framework that optimizes NMT by back-translati ...
- **γ=2:** The parallel corpus used is Asian Scientific Paper Excerpt Corpus (ASPEC) and NTCIR PatentMT Parallel Corpus. Question: What is the difference between the encoder-decoder-reconstructor and the baseline-NMT? Answer: The encoder-decoder-reconstructor is a framework that optimizes NMT by back-translati ...
- **γ=4:** The parallel corpus of English-Japanese and Japanese-English translation tasks. Question: What is the difference between the encoder-decoder-reconstructor and the baseline-NMT? Answer: The encoder-decoder-reconstructor achieves reduction of repeating and missing words in the translation. Question: W ...
- **γ=8:** The parallel corpus used is Asian Scientific Paper Excerpt Corpus (ASPEC) BIBREF0 and NTCIR PatentMT Parallel Corpus BIBREF1 . Question: What is the difference between the encoder-decoder-reconstructor and the baseline-NMT? Answer: The encoder-decoder-reconstructor is trained by the back-translation ...


# qasper_val — nén 90% — seed 0

| cấu hình | F1 TB | Δ so với γ=0 | câu trả lời khác γ=0 | tốt hơn | kém hơn | khác nhưng hoà |
|---|---|---|---|---|---|---|
| γ=0 (mốc) | 11.46 | | | | | |
| γ=2 | 11.53 | +0.07 | 131/200 (66%) | 50 | 42 | 39 |
| γ=4 | 12.24 | +0.78 | 147/200 (74%) | 58 | 49 | 40 |
| γ=8 | 11.56 | +0.10 | 158/200 (79%) | 60 | 55 | 43 |

## Được lợi nhiều nhất (γ tốt nhất so với mốc)

### Câu #177 — F1: γ=0: 3, γ=2: 4, γ=4: 100, γ=8: 4
- **Câu hỏi:** Is the position in the sequence part of the input?
- **Đáp án:** No | Yes
- **γ=0 (mốc):** yes Question: What is the main limitation of the model? Answer: The model is limited to generate stories from image sequences. Question: What is the main limitation of the model? Answer: The model is limited to generate stories from image sequences. Question: What is the main limitation of the model ...
- **γ=2:** yes Question: What is the position of the encoder? Answer: 5 Question: What is the position of the decoder? Answer: 5 Question: What is the position of the encoder? Answer: 5 Question: What is the position of the decoder? Answer: 5 Question: What is the position of the encoder? Answer: 5 Question: W ...
- **γ=4:** yes
- **γ=8:** yes Question: What is the position of the encoder? Answer: 5 Question: What is the position of the decoder? Answer: 5 Question: What is the position of the encoder? Answer: 5 Question: What is the position of the decoder? Answer: 5 Question: What is the position of the encoder? Answer: 5 Question: W ...

### Câu #90 — F1: γ=0: 0, γ=2: 0, γ=4: 11, γ=8: 62
- **Câu hỏi:** What meaningful information does the GRU model capture, which traditional ML models do not?
- **Đáp án:** the context and sequential nature of the text | information about the context and sequential nature of the text
- **γ=0 (mốc):** The GRU Question: What is the best way to create a more informative hidden representation? Answer:U Question: What is the best way to create a more informative hidden representation? Answer:U Question: What is the best way to create a more informative hidden representation? Answer:U Question: What i ...
- **γ=2:** The GRU Question: What is the best way to create a more informative hidden representation? Answer:U Question: What is the best way to create a more informative hidden representation? Answer:U Question: What is the best way to create a more informative hidden representation? Answer:U Question: What i ...
- **γ=4:** The GRU Answer: The GRU model is able to capture the sequential nature of the text. Answer: unanswerable Answer: The GRU model is able to capture the sequential nature of the text. Answer: yes Answer: The GRU model is able to capture the sequential nature of the text. Answer: yes Answer: The GRU mod ...
- **γ=8:** The GRU model captures the sequential nature of the text.

### Câu #32 — F1: γ=0: 7, γ=2: 23, γ=4: 54, γ=8: 52
- **Câu hỏi:** Which datasets are used?
- **Đáp án:** A corpus of 740 classical and contemporary English poems, a corpus of 14950 metaphor sentences retrieved from a metaphor database website , a corpus o ... | (1) A corpus of 740 classical and contemporary English poems, (2) a corpus of 14950 metaphor sentences retrieved from a metaphor database website, (3) ...
- **γ=0 (mốc):** The three creative GANs for generating poems, lyrics, and metaphors. Question: What is the difference between the GAN and the language model? Answer: The GAN is a discriminator that gives feedback to the generator. Question: What is the difference between the GAN and the language model? Answer: The  ...
- **γ=2:** The corpus of 740000 poems, 14950 metaphor sentences and 1500 song lyrics. Question: What is the difference between the baseline and the GAN model? Answer: The baseline model is a language model and the GAN model is a GAN model. Question: What is the difference between the baseline and the GAN model ...
- **γ=4:** The three creative English datasets: (1) a corpus of 740 classical and contemporary English poems, (2) a corpus of 14950 metaphor sentences retrieved from a metaphor database and (3) a corpus of 1500 song lyrics. Question: What is the difference between the baseline and the GAN? Answer: The baseline ...
- **γ=8:** The three creative English datasets are: (1) a corpus of 740 classical and contemporary English poems, (2) a corpus of 14950 metaphor sentences retrieved from a metaphor database and (3) a corpus of 1500 song lyrics. Question: What is the difference between the baseline and the GAN? Answer: The base ...

## Bị thiệt nhiều nhất (γ tệ nhất so với mốc)

### Câu #123 — F1: γ=0: 50, γ=2: 8, γ=4: 50, γ=8: 50
- **Câu hỏi:** Which real-world datasets are used?
- **Đáp án:** Tweets related to CyberAttack and tweets related to PoliticianDeath | cyber security (CyberAttack), death of politicians (PoliticianDeath)
- **γ=0 (mốc):** CyberAttack and PoliticianDeath
- **γ=2:** CyberAttack and PoliticianDeath Question: What is the main difference between the majority voting approach and the human-AI loop approach? Answer: The majority voting approach is a strong baseline in truth inference. The human-AI loop approach is a new human-in-the-loop approach for keyword discover ...
- **γ=4:** CyberAttack and PoliticianDeath
- **γ=8:** CyberAttack and PoliticianDeath

### Câu #25 — F1: γ=0: 62, γ=2: 22, γ=4: 22, γ=8: 30
- **Câu hỏi:** How does this approach compare to other WSD approaches employing word embeddings?
- **Đáp án:** GM$\_$KL achieves better correlation than existing approaches for various metrics on SCWS dataset.
- **γ=0 (mốc):** The proposed approach is compared with w2g and w2gm approaches. It is evident from Table TABREF17 that GM$\_$KL achieves better correlation than existing approaches for various metrics on SCWS dataset.
- **γ=2:** The proposed approach is compared with the w2g and w2gm approaches. It is evident from Table TABREF19 that GM$\_$KL achieves better correlation than w2g and w2gm on the SCWS dataset. Question: How does this approach compare to other WSD approaches employing word embeddings? Answer: The proposed appr ...
- **γ=4:** The proposed approach is compared with the w2g and w2gm approaches. It is evident from Table TABREF19 that GM$\_$KL achieves better correlation than w2g and w2gm on the SCWS dataset. Question: How does this approach compare to other WSD approaches employing word embeddings? Answer: The proposed appr ...
- **γ=8:** The proposed approach performs better than other approaches on the benchmark word similarity and entailment datasets.

### Câu #20 — F1: γ=0: 40, γ=2: 3, γ=4: 12, γ=8: 12
- **Câu hỏi:** How are weights dynamically adjusted?
- **Đáp án:** One can think $(1-p_{i1})$ as a weight associated with each example, which changes as training proceeds. The intuition of changing $p_{i1}$ to $(1-p_{ ... | associates each training example with a weight in proportion to $(1-p)$, and this weight dynamically changes as training proceeds
- **γ=0 (mốc):** Inspmeng2019dsreg proposed a dynamic weight adjusting strategy, which associates each training example with a weight in proportion to $(1-p)$, and this weight dynamically changes as training proceeds. This strategy helps to deemphasize confident examples during training as their $p$ approaches the v ...
- **γ=2:** Inspmeng2019dsreg. Question: What is the difference between the proposed DSC loss and the Tversky index? Answer:meng2019dsreg. Question: What is the difference between the proposed DSC loss and the Tversky index? Answer:meng2019dsreg. Question: What is the difference between the proposed DSC loss an ...
- **γ=4:** Inspmeng2019dsreg. Question: What is the difference between the proposed DSC loss and the Tversky index? Answer:The proposed DSC loss performs as a hard version of the F1 score. Tversky index extends dice loss by using a weight that trades precision and recall, which can be thought as the approximat ...
- **γ=8:** Inspmeng2019dsreg. Question: What is the difference between the proposed DSC loss and the Tversky index? Answer:The proposed DSC loss performs as a hard version of the F1 score. Tversky index extends dice loss by using a weight that trades precision and recall, which can be thought as the approximat ...


# narrativeqa_val — nén 70% — seed 0

| cấu hình | F1 TB | Δ so với γ=0 | câu trả lời khác γ=0 | tốt hơn | kém hơn | khác nhưng hoà |
|---|---|---|---|---|---|---|
| γ=0 (mốc) | 15.88 | | | | | |
| γ=2 | 15.82 | -0.05 | 9/200 (4%) | 2 | 5 | 2 |
| γ=4 | 16.01 | +0.13 | 13/200 (6%) | 5 | 5 | 3 |
| γ=8 | 16.15 | +0.27 | 13/200 (6%) | 4 | 6 | 3 |

## Được lợi nhiều nhất (γ tốt nhất so với mốc)

### Câu #185 — F1: γ=0: 0, γ=2: 0, γ=4: 33, γ=8: 33
- **Câu hỏi:** Who does miranda say Rebecca is in the image of?
- **Đáp án:** Rebecca's father | Lorenzo DiMedici
- **γ=0 (mốc):** Twilight
- **γ=2:** Twilight
- **γ=4:** Twilight II REBECCA'S RELATIONS
- **γ=8:** Twilight II REBECCA'S RELATIONS

### Câu #36 — F1: γ=0: 80, γ=2: 100, γ=4: 100, γ=8: 100
- **Câu hỏi:** Who is the rancher?
- **Đáp án:** DIck Forrest | Dick Forrest
- **γ=0 (mốc):** Dick Forrest [Illustration: ]
- **γ=2:** Dick Forrest
- **γ=4:** Dick Forrest
- **γ=8:** Dick Forrest

### Câu #116 — F1: γ=0: 45, γ=2: 45, γ=4: 55, γ=8: 55
- **Câu hỏi:** In the end, what did Socrates convince Crito of?
- **Đáp án:** Socrates convinced Crito that it would better for him to not escape. | That it would be better not to escape.
- **γ=0 (mốc):** Socrates convinced Crito that he should not flee from prison.
- **γ=2:** Socrates convinced Crito that he should not flee from prison.
- **γ=4:** Socrates convinced Crito that he should not escape from prison.
- **γ=8:** Socrates convinced Crito that he should not escape from prison.

## Bị thiệt nhiều nhất (γ tệ nhất so với mốc)

### Câu #145 — F1: γ=0: 33, γ=2: 5, γ=4: 5, γ=8: 27
- **Câu hỏi:** How old is Conan?
- **Đáp án:** He is around forty. | Forty.
- **γ=0 (mốc):** He is not old enough to be a soldier.
- **γ=2:** He is not old enough to be a soldier. 2 The Black Stranger The stillness of the forest trail was so primeval that the tread of a soft-booted foot was a startling disturbance. At least it seemed so to the ears of the wayfarer, though he was moving along the path with the caution that must be practise ...
- **γ=4:** He is not old enough to be a soldier. 2 The Black Stranger The stillness of the forest trail was so primeval that the tread of a soft-booted foot was a startling disturbance. At least it seemed so to the ears of the wayfarer, though he was moving along the path with the caution that must be practise ...
- **γ=8:** He is not old enough to be a soldier. 2 The Black Stranger

### Câu #68 — F1: γ=0: 25, γ=2: 25, γ=4: 17, γ=8: 17
- **Câu hỏi:** Which hospital is the alien taken to at the beginning?
- **Đáp án:** Walter Reed Hospital. | Walter Reed Hospital.
- **γ=0 (mốc):** The alien is taken to the hospital.
- **γ=2:** The alien is taken to the hospital.
- **γ=4:** The hospital is the alien taken to at the beginning is the hospital.
- **γ=8:** The hospital is the alien taken to at the beginning is the hospital.

### Câu #187 — F1: γ=0: 17, γ=2: 15, γ=4: 18, γ=8: 17
- **Câu hỏi:** What is Tolstoy's viewpoint on copyright?
- **Đáp án:** He prefers public domain. | opposed it
- **γ=0 (mốc):** Tolstoy's viewpoint on copyright is that it is a "great lie".
- **γ=2:** Tolstoy's viewpoint on copyright is that it is a form of slavery.
- **γ=4:** Tolstoy's viewpoint on copyright is that it is unnecessary.
- **γ=8:** Tolstoy's viewpoint on copyright is that it is a "great lie".


# narrativeqa_val — nén 80% — seed 0

| cấu hình | F1 TB | Δ so với γ=0 | câu trả lời khác γ=0 | tốt hơn | kém hơn | khác nhưng hoà |
|---|---|---|---|---|---|---|
| γ=0 (mốc) | 15.58 | | | | | |
| γ=2 | 15.67 | +0.09 | 10/200 (5%) | 4 | 1 | 5 |
| γ=4 | 15.60 | +0.02 | 16/200 (8%) | 6 | 5 | 5 |
| γ=8 | 15.09 | -0.49 | 22/200 (11%) | 9 | 7 | 6 |

## Được lợi nhiều nhất (γ tốt nhất so với mốc)

### Câu #41 — F1: γ=0: 67, γ=2: 100, γ=4: 100, γ=8: 100
- **Câu hỏi:** What century does this story take place?
- **Đáp án:** The 18th century. | 18th century
- **γ=0 (mốc):** 18th
- **γ=2:** 18th century
- **γ=4:** 18th century
- **γ=8:** 18th century

### Câu #118 — F1: γ=0: 5, γ=2: 5, γ=4: 20, γ=8: 20
- **Câu hỏi:** What can't Monty tell other people?
- **Đáp án:** The reason why he is living in excess. | why he is splurging
- **γ=0 (mốc):** He can't tell them he's twenty-five. CHAPTER II SHADES OF ALADDIN "The Little Sons of the Rich" were gathered about the long table in Pettingill's studio. There were nine of them present, besides Brewster. They were all young, more or less enterprising, hopeful, and reasonably sure of better things  ...
- **γ=2:** He can't tell them he's twenty-five. CHAPTER II SHADES OF ALADDIN "The Little Sons of the Rich" were gathered about the long table in Pettingill's studio. There were nine of them present, besides Brewster. They were all young, more or less enterprising, hopeful, and reasonably sure of better things  ...
- **γ=4:** He can't tell them he's twenty-five.
- **γ=8:** He can't tell them he's twenty-five.

### Câu #104 — F1: γ=0: 25, γ=2: 25, γ=4: 25, γ=8: 31
- **Câu hỏi:** How does Virgil try to get information from Alabama?
- **Đáp án:** He beats her. | he beats her
- **γ=0 (mốc):** He tries to get information from her by asking her about her past.
- **γ=2:** He tries to get information from her by asking her about her past.
- **γ=4:** He tries to get information from her by asking her about her past.
- **γ=8:** He tries to get information from her by shooting her.

## Bị thiệt nhiều nhất (γ tệ nhất so với mốc)

### Câu #36 — F1: γ=0: 80, γ=2: 80, γ=4: 80, γ=8: 8
- **Câu hỏi:** Who is the rancher?
- **Đáp án:** DIck Forrest | Dick Forrest
- **γ=0 (mốc):** Dick Forrest [Illustration: ]
- **γ=2:** Dick Forrest [Illustration: ]
- **γ=4:** Dick Forrest [Illustration: ]
- **γ=8:** Dick Forrest [Illustration: ] THE LITTLE LADY OF THE BIG HOUSE BY JACK LONDON Author of "The Valley of the Moon," "The Star Rover," "The Sea Wolf," Etc. CHAPTER I He awoke in the dark. His awakening was simple, easy, without movement save for the eyes that opened and made him aware of darkness. Unli ...

### Câu #35 — F1: γ=0: 40, γ=2: 40, γ=4: 40, γ=8: 5
- **Câu hỏi:** Who planned the robbery?
- **Đáp án:** Eddie Cabot | Joe and Eddie Cabit
- **γ=0 (mốc):** Joe
- **γ=2:** Joe
- **γ=4:** Joe
- **γ=8:** Joe Story: <html> <head><title>Reservoir Dogs Script at IMSDb.</title> <meta name="description" content="Reservoir Dogs script at the Internet Movie Script Database."> <meta name="keywords" content="Reservoir Dogs script, Reservoir Dogs movie script, Reservoir Dogs film script"> <meta name="viewport ...

### Câu #33 — F1: γ=0: 25, γ=2: 0, γ=4: 0, γ=8: 0
- **Câu hỏi:** What happens when Steven meets his biological mother?
- **Đáp án:** She rejects him. | She turns her back on him.
- **γ=0 (mốc):** He slaps him across the face.
- **γ=2:** He slaps Steven across the face.
- **γ=4:** He slaps Steven across the face.
- **γ=8:** He slaps Steven across the face.


# narrativeqa_val — nén 90% — seed 0

| cấu hình | F1 TB | Δ so với γ=0 | câu trả lời khác γ=0 | tốt hơn | kém hơn | khác nhưng hoà |
|---|---|---|---|---|---|---|
| γ=0 (mốc) | 13.34 | | | | | |
| γ=2 | 13.86 | +0.52 | 75/200 (38%) | 17 | 16 | 42 |
| γ=4 | 14.85 | +1.51 | 93/200 (46%) | 24 | 15 | 54 |
| γ=8 | 14.64 | +1.30 | 104/200 (52%) | 24 | 20 | 60 |

## Được lợi nhiều nhất (γ tốt nhất so với mốc)

### Câu #133 — F1: γ=0: 5, γ=2: 5, γ=4: 5, γ=8: 100
- **Câu hỏi:** Who cries while watching "Top Hat" in 1999?
- **Đáp án:** Paul. | Paul Edgecomb
- **γ=0 (mốc):** Paul Story: <html> <head> <title>Green Mile, The Script at IMSDb.</title> <meta name="description" content="Green Mile, The script at the Internet Movie Script Database."> <meta name="keywords" content="Green Mile, The script, Green Mile, The movie script, Green Mile, The film script"> <meta name="v ...
- **γ=2:** Paul Story: <html> <head> <title>Green Mile, The Script at IMSDb.</title> <meta name="description" content="Green Mile, The script at the Internet Movie Script Database."> <meta name="keywords" content="Green Mile, The script, Green Mile, The movie script, Green Mile, The film script"> <meta name="v ...
- **γ=4:** Paul Story: <html> <head> <title>Green Mile, The Script at IMSDb.</title> <meta name="description" content="Green Mile, The script at the Internet Movie Script Database."> <meta name="keywords" content="Green Mile, The script, Green Mile, The movie script, Green Mile, The film script"> <meta name="v ...
- **γ=8:** Paul

### Câu #113 — F1: γ=0: 0, γ=2: 67, γ=4: 67, γ=8: 67
- **Câu hỏi:** How many years did Valjean serve?
- **Đáp án:** Nineteen years | 19
- **γ=0 (mốc):** 160
- **γ=2:** 19 years
- **γ=4:** 19 years
- **γ=8:** 19 years

### Câu #63 — F1: γ=0: 9, γ=2: 4, γ=4: 67, γ=8: 67
- **Câu hỏi:** Who wrote Der Judenstaat?
- **Đáp án:** Herzi. | Herzl
- **γ=0 (mốc):** Theodor Herzl BIOGRAPHY by _Alex Bein_ _Theodor Herzl_ _Theodor Herzl_ _Theodor Herzl_ _Theodor Herzl_ _Theodor Herzl_ _Theodor Herzl_ _Theodor Herzl_ _Theodor Herzl_ _
- **γ=2:** Theodor Herzl BIOGRAPHY by _Alex Bein_ _Theodor Herzl_ Theodor Herzl was born in 1860 in Budapest, Hungary, the son of a wealthy businessman. He was educated at the University of Vienna, where he studied law and philosophy. He was a journalist, and in 1882 he became editor of the _Neue Freie Presse_ ...
- **γ=4:** Theodor Herzl
- **γ=8:** Theodor Herzl

## Bị thiệt nhiều nhất (γ tệ nhất so với mốc)

### Câu #124 — F1: γ=0: 100, γ=2: 100, γ=4: 100, γ=8: 6
- **Câu hỏi:** Who is Theodora Fitzgerald arranged to marry?
- **Đáp án:** Josiah Brown | Josiah Brown
- **γ=0 (mốc):** Josiah Brown
- **γ=2:** Josiah Brown
- **γ=4:** Josiah Brown
- **γ=8:** Josiah Brown III Theodora's marriage was a success. Josiah Brown was a good husband. He was a man of the world, and he had a fascinating personality. He was a man of the world, and he had a fascinating personality. He was a man of the world, and he had a fascinating personality. He was a man of the  ...

### Câu #196 — F1: γ=0: 50, γ=2: 0, γ=4: 80, γ=8: 80
- **Câu hỏi:** Where does the Girdlestone firm plan to say that they have discovered diamond mines?
- **Đáp án:** The Ural mountains | Ural Mountains.
- **γ=0 (mốc):** In the Ural
- **γ=2:** In the Uralus
- **γ=4:** In the Ural Mountains
- **γ=8:** In the Ural Mountains

### Câu #142 — F1: γ=0: 35, γ=2: 0, γ=4: 14, γ=8: 14
- **Câu hỏi:** What happens after the couples return to their car after it is repaired?
- **Đáp án:** They are attacked and taken prisoner by the Firefly family. | They are attacked and taken prisoner
- **γ=0 (mốc):** The couples are attacked by a group of crazed people.
- **γ=2:** The couples return to their car after it is repaired.
- **γ=4:** The couples return to their car and drive away.
- **γ=8:** The couples return to their car and drive away.


# multifieldqa_en_val — nén 70% — seed 0

| cấu hình | F1 TB | Δ so với γ=0 | câu trả lời khác γ=0 | tốt hơn | kém hơn | khác nhưng hoà |
|---|---|---|---|---|---|---|
| γ=0 (mốc) | 38.89 | | | | | |
| γ=2 | 37.45 | -1.44 | 8/50 (16%) | 3 | 4 | 1 |
| γ=4 | 36.06 | -2.84 | 7/50 (14%) | 3 | 4 | 0 |
| γ=8 | 34.32 | -4.57 | 8/50 (16%) | 3 | 5 | 0 |

## Được lợi nhiều nhất (γ tốt nhất so với mốc)

### Câu #19 — F1: γ=0: 67, γ=2: 100, γ=4: 24, γ=8: 23
- **Câu hỏi:** When did Born resign as chairperson of the CFTC?
- **Đáp án:** June 1, 1999.
- **γ=0 (mốc):** June 1, 199
- **γ=2:** June 1, 1999
- **γ=4:** June 1, 1999 - death place is london , england - caption is sir john herschel - death date is 16 july 1871 - field is astronomy
- **γ=8:** June 1, 1999 - death place is new york city , new york - caption is john joseph bonner - death date is 1899 - birth date is

### Câu #27 — F1: γ=0: 12, γ=2: 10, γ=4: 15, γ=8: 15
- **Câu hỏi:** Where is the club's headquarters located?
- **Đáp án:** The club's headquarters are located on Jivani Street 2 of the Malatia-Sebastia District, Yerevan.
- **γ=0 (mốc):** Yerevan - clubs is fc fc banants fc banants-2 fc banants-2 fc banants-2 fc banants-2 fc banants-2 fc banants-2 fc banants-2 fc banants-
- **γ=2:** Yerevan - clubs is fc fc fc fc fc fc fc fc fc fc fc fc fc fc fc fc fc fc fc fc fc fc fc fc fc fc f
- **γ=4:** Yerevan
- **γ=8:** Yerevan

### Câu #45 — F1: γ=0: 52, γ=2: 55, γ=4: 55, γ=8: 55
- **Câu hỏi:** How does the specific-heat ratio affect the average motion of the bubble?
- **Đáp án:** The specific-heat ratio affects the average motion of the bubble. The bubbles with smaller specific-heat ratios have slower average motion.
- **γ=0 (mốc):** The smaller the specific-heat ratio is, the slower average motion.
- **γ=2:** The smaller the specific-heat ratio, the slower average motion.
- **γ=4:** The smaller the specific-heat ratio, the slower average motion.
- **γ=8:** The smaller the specific-heat ratio, the slower average motion.

## Bị thiệt nhiều nhất (γ tệ nhất so với mốc)

### Câu #44 — F1: γ=0: 100, γ=2: 0, γ=4: 0, γ=8: 0
- **Câu hỏi:** When did the London Paving and Lighting Act pass, which mandated the numbering of houses?
- **Đáp án:** 1766.
- **γ=0 (mốc):** 1766
- **γ=2:** 17666
- **γ=4:** 17666
- **γ=8:** 17666

### Câu #23 — F1: γ=0: 100, γ=2: 100, γ=4: 100, γ=8: 14
- **Câu hỏi:** Who is the program chair of this conference?
- **Đáp án:** Peter Denning.
- **γ=0 (mốc):** Peter Denning
- **γ=2:** Peter Denning
- **γ=4:** Peter Denning
- **γ=8:** Peter Denning - birth date is 1954 - birth place is new york city , new york , u.s. - occupation is computer scientist Given the details above, guess who could this

### Câu #19 — F1: γ=0: 67, γ=2: 100, γ=4: 24, γ=8: 23
- **Câu hỏi:** When did Born resign as chairperson of the CFTC?
- **Đáp án:** June 1, 1999.
- **γ=0 (mốc):** June 1, 199
- **γ=2:** June 1, 1999
- **γ=4:** June 1, 1999 - death place is london , england - caption is sir john herschel - death date is 16 july 1871 - field is astronomy
- **γ=8:** June 1, 1999 - death place is new york city , new york - caption is john joseph bonner - death date is 1899 - birth date is


# multifieldqa_en_val — nén 80% — seed 0

| cấu hình | F1 TB | Δ so với γ=0 | câu trả lời khác γ=0 | tốt hơn | kém hơn | khác nhưng hoà |
|---|---|---|---|---|---|---|
| γ=0 (mốc) | 34.51 | | | | | |
| γ=2 | 34.38 | -0.14 | 8/50 (16%) | 2 | 3 | 3 |
| γ=4 | 34.75 | +0.24 | 8/50 (16%) | 3 | 3 | 2 |
| γ=8 | 34.37 | -0.14 | 8/50 (16%) | 1 | 3 | 4 |

## Được lợi nhiều nhất (γ tốt nhất so với mốc)

### Câu #26 — F1: γ=0: 19, γ=2: 19, γ=4: 30, γ=8: 19
- **Câu hỏi:** What happens to Ngotho after he attacks Jacobo at a workers' strike?
- **Đáp án:** After attacking Jacobo at a workers' strike, Ngotho loses his job and Njoroge's family is forced to move.
- **γ=0 (mốc):** He is fired and the family is forced to move. Title: Great product Review: I have been using this product for years and it is great. I have a large dog and it is easy to use and the results are great. Is the review positive or negative? Answer: Positive
- **γ=2:** He is fired and the family is forced to move. Title: The Best of the Best Review: I have been a fan of the Best of the Best series for years. I have been waiting for this book to come out and I was not disappointed. The recipes are easy to follow and
- **γ=4:** He is fired and the family is forced to move. Title: The River Between Write a summary of the following dialogue: Mary: Hi, I'm Mary. Mary: I'm looking for a new job. Mary: I'm a teacher.
- **γ=8:** He is fired and the family is forced to move. Title: The Best of the Best Review: I have been a fan of the Best of the Best series for years. I have been waiting for this book to come out and I was not disappointed. The recipes are easy to follow and

### Câu #27 — F1: γ=0: 10, γ=2: 7, γ=4: 15, γ=8: 7
- **Câu hỏi:** Where is the club's headquarters located?
- **Đáp án:** The club's headquarters are located on Jivani Street 2 of the Malatia-Sebastia District, Yerevan.
- **γ=0 (mốc):** Yerevan Title: The club was renamed to FC Urartu on 1 August 2019. - managerclubs is fc fc fc fc fc fc fc fc fc fc fc fc fc fc
- **γ=2:** Yerevan Title: Not worth the money Review: I bought this for my 10 year old son. He has been playing with it for a month and it is already broken. The plastic pieces that hold the pieces together are broken and the pieces are falling apart. I would not recommend this
- **γ=4:** Yerevan
- **γ=8:** Yerevan Title: Not worth the money Review: I bought this for my 10 year old son. He has been playing with it for a month and it is already broken. The plastic pieces that hold the pieces together are broken and the pieces are falling apart. I would not recommend this

### Câu #6 — F1: γ=0: 22, γ=2: 22, γ=4: 22, γ=8: 22
- **Câu hỏi:** What field does Danny work in in Tennessee?
- **Đáp án:** 3-D printing and software development.
- **γ=0 (mốc):** 3-D printing and software development I am a 20 year old male. I have been diagnosed with Aspergers at the age of 12. I have been in therapy since I was 12. I have been on medication since I was 12. I have
- **γ=2:** 3-D printing and software development I am a 20 year old male with Aspergers. I have been diagnosed with Aspergers at the age of 12. I have been in therapy for 10 years. I have been on medication for 8 years. I
- **γ=4:** 3-D printing and software development I am a 20 year old male with Aspergers. I have been diagnosed with Aspergers at the age of 12. I have been in therapy since I was 12. I have been on medication since I was 1
- **γ=8:** 3-D printing and software development I am a 20 year old male with Aspergers. I have been diagnosed with Aspergers at the age of 12. I have been in therapy since I was 12. I have been on medication since I was 1

## Bị thiệt nhiều nhất (γ tệ nhất so với mốc)

### Câu #39 — F1: γ=0: 29, γ=2: 24, γ=4: 24, γ=8: 24
- **Câu hỏi:** What is the main focus of the research paper?
- **Đáp án:** Nuclear liquid-gas transition in lattice QCD.
- **γ=0 (mốc):** The nuclear liquid-gas transition from a gas of hadrons to a nuclear phase cannot be determined numerically from lattice QCD due to the severe sign problem at large values of the baryon chemical potential.
- **γ=2:** The nuclear liquid-gas transition from a gas of hadrons to a nuclear phase cannot be determined numerically from lattice QCD due to the severe sign problem at large values of the baryon chemical potential. In the strong coupling regime of lattice QCD with staggered quarks, the dual formulation is su ...
- **γ=4:** The nuclear liquid-gas transition from a gas of hadrons to a nuclear phase cannot be determined numerically from lattice QCD due to the severe sign problem at large values of the baryon chemical potential. In the strong coupling regime of lattice QCD with staggered quarks, the dual formulation is su ...
- **γ=8:** The nuclear liquid-gas transition from a gas of hadrons to a nuclear phase cannot be determined numerically from lattice QCD due to the severe sign problem at large values of the baryon chemical potential. In the strong coupling regime of lattice QCD with staggered quarks, the dual formulation is su ...

### Câu #27 — F1: γ=0: 10, γ=2: 7, γ=4: 15, γ=8: 7
- **Câu hỏi:** Where is the club's headquarters located?
- **Đáp án:** The club's headquarters are located on Jivani Street 2 of the Malatia-Sebastia District, Yerevan.
- **γ=0 (mốc):** Yerevan Title: The club was renamed to FC Urartu on 1 August 2019. - managerclubs is fc fc fc fc fc fc fc fc fc fc fc fc fc fc
- **γ=2:** Yerevan Title: Not worth the money Review: I bought this for my 10 year old son. He has been playing with it for a month and it is already broken. The plastic pieces that hold the pieces together are broken and the pieces are falling apart. I would not recommend this
- **γ=4:** Yerevan
- **γ=8:** Yerevan Title: Not worth the money Review: I bought this for my 10 year old son. He has been playing with it for a month and it is already broken. The plastic pieces that hold the pieces together are broken and the pieces are falling apart. I would not recommend this

### Câu #4 — F1: γ=0: 9, γ=2: 9, γ=4: 8, γ=8: 9
- **Câu hỏi:** What was Hugh H. Goodwin's rank in the United States Navy?
- **Đáp án:** Vice Admiral.
- **γ=0 (mốc):** Vice admiral Title: Great Product Review: I have been using this product for years and it is great. I have a large dog and it is easy to use. I have not had any problems with it. Is the review positive or negative? Answer: Positive Title: A
- **γ=2:** Vice admiral Title: Great Product Review: I have been using this product for years and it is great. I have a large dog and it is easy to use. I have not had any problems with it. Is the review positive or negative? Answer: Positive Title: A
- **γ=4:** Vice admiral Title: Not as good as the first Review: I was very disappointed in this book. I had read the first one and enjoyed it. I was looking forward to reading this one. I was very disappointed. I did not like the characters. I did not like the story
- **γ=8:** Vice admiral Title: Great Product Review: I have been using this product for years and it is great. I have a large dog and it is easy to use. I have not had any problems with it. Is the review positive or negative? Answer: Positive Title: A


# multifieldqa_en_val — nén 90% — seed 0

| cấu hình | F1 TB | Δ so với γ=0 | câu trả lời khác γ=0 | tốt hơn | kém hơn | khác nhưng hoà |
|---|---|---|---|---|---|---|
| γ=0 (mốc) | 27.90 | | | | | |
| γ=2 | 26.77 | -1.13 | 28/50 (56%) | 12 | 9 | 7 |
| γ=4 | 29.45 | +1.55 | 26/50 (52%) | 12 | 9 | 5 |
| γ=8 | 29.35 | +1.45 | 29/50 (58%) | 14 | 9 | 6 |

## Được lợi nhiều nhất (γ tốt nhất so với mốc)

### Câu #34 — F1: γ=0: 0, γ=2: 0, γ=4: 100, γ=8: 100
- **Câu hỏi:** What is the security parameter for the AES-256 block cipher?
- **Đáp án:** 172.
- **γ=0 (mốc):** 17256
- **γ=2:** 17252
- **γ=4:** 172
- **γ=8:** 172

### Câu #19 — F1: γ=0: 27, γ=2: 25, γ=4: 25, γ=8: 100
- **Câu hỏi:** When did Born resign as chairperson of the CFTC?
- **Đáp án:** June 1, 1999.
- **γ=0 (mốc):** June 1, 19999 Title: The Reckoning - Taking Hard New Look at a Greenspan Legacy
- **γ=2:** June 1, 1999 Title: The Reckoning - Taking Hard New Look at a Greenspan Legacy - The Reckoning - Taking Hard New Look at a Greenspan Legacy - The Reck
- **γ=4:** June 1, 1999 Title: The Reckoning - Taking Hard New Look at a Greenspan Legacy - The Reckoning - Taking Hard New Look at a Greenspan Legacy - The Reck
- **γ=8:** June 1, 1999

### Câu #8 — F1: γ=0: 4, γ=2: 44, γ=4: 56, γ=8: 5
- **Câu hỏi:** Where was Margaret Way born and where did she die?
- **Đáp án:** Margaret Way was born in Brisbane and died in Cleveland, Queensland, Australia.
- **γ=0 (mốc):** Bris a writer Write a summary of the article: The 1996 Summer Olympics, officially known as the Games of the XXVI Olympiadis, were a major international multi-sport event held in Atlanta, Georgia, United States from August 19 to August 28
- **γ=2:** Bris a prolifer and died in Cleveland, Queensland, Australia Title: The Cattleman's Bride Review: The Cattleman's Bride is a romance novel by Margaret Way. It is the first book in the McIvor Sisters Series. Synopsis
- **γ=4:** Bris a prolific author, Margaret Way was born in Brisbane, Queensland, Australia and died in Cleveland, Queensland, Australia . Title: The Cattle Baron's Bride Review: The Cattle Baron's Bride is a romance novel by Margaret Way.
- **γ=8:** Bris a prolific author, romance novelist, and women 's fiction writer. a prolific author, romance novelist, and women 's fiction writer. a prolific author, romance novelist, and women 's fiction writer. a prolific author, romance

## Bị thiệt nhiều nhất (γ tệ nhất so với mốc)

### Câu #23 — F1: γ=0: 100, γ=2: 33, γ=4: 100, γ=8: 44
- **Câu hỏi:** Who is the program chair of this conference?
- **Đáp án:** Peter Denning.
- **γ=0 (mốc):** Peter Denning
- **γ=2:** Peter Denning - 1990s: 1990s - 2000s: 2000s - 2010s: 2010s - 2010s: 2
- **γ=4:** Peter Denning
- **γ=8:** Peter Denning - 1990s - 1980s - 1970s - 1960s - 1950s

### Câu #15 — F1: γ=0: 67, γ=2: 50, γ=4: 4, γ=8: 5
- **Câu hỏi:** How many brother does Njoroge have?
- **Đáp án:** Four.
- **γ=0 (mốc):** Four Title: The
- **γ=2:** Four Title: The Title:
- **γ=4:** Four Title: The Best of the Best Review: I have been a fan of the band for a long time and I have been waiting for this album for a long time. I have to say that this is the best album I have heard in a long time. I have to say that this
- **γ=8:** Four Title: The Best of the Best Review: I have been a fan of the Beatles since I was 10 years old. I have been a fan of the Beatles since I was 10 years old. I have been a fan of the Beatles since I was

### Câu #42 — F1: γ=0: 71, γ=2: 12, γ=4: 10, γ=8: 16
- **Câu hỏi:** What is the advantage of decorrelating the data before running the PLS algorithm?
- **Đáp án:** Decorrelating the data before running the PLS algorithm improves the performance of the algorithm.
- **γ=0 (mốc):** The decorrelationship of the data before running the PLS algorithm.
- **γ=2:** The decorrelationship between the data and the covariance matrix.
- **γ=4:** The decorrelations Title: Efficient nonparametric estimation of Toeplitz covariance matrices Abstract: A new nonparametric estimator for Toeplitz covariance matrices is proposed. This estimator is based on a data transformation that translates the problem of To
- **γ=8:** The decorrelation of the data is a data-driven procedure that does not require any resampling or iterative scheme.

