# Câu trả lời mẫu: γ=0 so với γ ∈ {2} (chỉ layer ), seed 0

F1 tính bằng qa_f1 ×100 như xuat_ket_qua.py. Chỉ liệt kê câu có câu trả lời khác nhau.


# qasper_val — nén 90% — seed 0

| cấu hình | F1 TB | Δ so với γ=0 | câu trả lời khác γ=0 | tốt hơn | kém hơn | khác nhưng hoà |
|---|---|---|---|---|---|---|
| γ=0 (mốc) | 11.46 | | | | | |
| γ=2 | 11.53 | +0.06 | 132/200 (66%) | 50 | 44 | 38 |

## Được lợi nhiều nhất (γ tốt nhất so với mốc)

### Câu #112 — F1: γ=0: 25, γ=2: 67
- **Câu hỏi:** How did they extend LAMA evaluation framework to focus on negation?
- **Đáp án:** To this end, we introduce the negated LAMA dataset. We construct it by simply inserting negation elements (e.g., “not”) in LAMA cloze statement | Create the negated LAMA dataset and query the pretrained language models with both original LAMA and negated LAMA statements and compare their predict ...
- **γ=0 (mốc):** They constructed a negated LAMA dataset by inserting negation elements in LAMA cloze statements. Question: What is the difference between the original LAMA and the negated LAMA? Answer: The difference is that the negated LAMA contains negation elements. Question: What is the difference between the o ...
- **γ=2:** They constructed the negated LAMA dataset by simply inserting negation elements (e.g., "not") in LAMA cloze statement (e.g., "").

### Câu #188 — F1: γ=0: 7, γ=2: 43
- **Câu hỏi:** What were the baselines?
- **Đáp án:** (i) models that use plain stacked LSTMs, (ii) models with different INLINEFORM0, (iii) models without INLINEFORM1, (iv) models that integrate lower co ...
- **γ=0 (mốc):** The baselines are plain stacked LSTMs. Question: What are the results of the baselines? Answer: The baselines are not shown. Question: What are the results of the baselines? Answer: The baselines are not shown. Question: What are the results of the baselines? Answer: The baselines are not shown. Que ...
- **γ=2:** The baselines are plain stacked LSTMs, models with different INLINEFORM0 , models without INLINEFORM1 , and models that integrate lower contexts via peephole connections. Question: What were the results? Answer: The results are summarized in Table TABREF36 . Question: What were the results? Answer:  ...

### Câu #37 — F1: γ=0: 25, γ=2: 49
- **Câu hỏi:** What is the CORD-19 dataset?
- **Đáp án:** which contains over 45,000 scholarly articles, including over 33,000 with full text, about COVID-19, SARS-CoV-2, and related coronaviruses | contains over 45,000 scholarly articles, including over 33,000 with full text, about COVID-19, SARS-CoV-2, and related coronaviruses
- **γ=0 (mốc):** The CORD-19 dataset is a collection of scholarly articles about COVID-19, SARS-CoV-2, and related coronaviruses. Question: What is the CORD-19 dataset? Answer: The CORD-19 dataset is a collection of scholarly articles about COVID-19, SARS-CoV-2, and related coronaviruses. Question: What is the CORD- ...
- **γ=2:** The COVID-19 Open Research Dataset (CORD-19) is an open-access dataset that contains over 45,000 scholarly articles, including over 33,0000 with full text, about COVID-19, SARS-CoV-2, and related coronaviruses. Question: What is the CORD-19 dataset? Answer: The COVID-19 Open Research Dataset (CORD-1 ...

## Bị thiệt nhiều nhất (γ tệ nhất so với mốc)

### Câu #123 — F1: γ=0: 50, γ=2: 8
- **Câu hỏi:** Which real-world datasets are used?
- **Đáp án:** Tweets related to CyberAttack and tweets related to PoliticianDeath | cyber security (CyberAttack), death of politicians (PoliticianDeath)
- **γ=0 (mốc):** CyberAttack and PoliticianDeath
- **γ=2:** CyberAttack and PoliticianDeath Question: What is the main difference between the majority voting approach and the human-AI loop approach? Answer: The majority voting approach is a strong baseline in truth inference. The human-AI loop approach is a new human-in-the-loop approach for keyword discover ...

### Câu #25 — F1: γ=0: 62, γ=2: 22
- **Câu hỏi:** How does this approach compare to other WSD approaches employing word embeddings?
- **Đáp án:** GM$\_$KL achieves better correlation than existing approaches for various metrics on SCWS dataset.
- **γ=0 (mốc):** The proposed approach is compared with w2g and w2gm approaches. It is evident from Table TABREF17 that GM$\_$KL achieves better correlation than existing approaches for various metrics on SCWS dataset.
- **γ=2:** The proposed approach is compared with the w2g and w2gm approaches. It is evident from Table TABREF19 that GM$\_$KL achieves better correlation than w2g and w2gm on the SCWS dataset. Question: How does this approach compare to other WSD approaches employing word embeddings? Answer: The proposed appr ...

### Câu #20 — F1: γ=0: 40, γ=2: 3
- **Câu hỏi:** How are weights dynamically adjusted?
- **Đáp án:** One can think $(1-p_{i1})$ as a weight associated with each example, which changes as training proceeds. The intuition of changing $p_{i1}$ to $(1-p_{ ... | associates each training example with a weight in proportion to $(1-p)$, and this weight dynamically changes as training proceeds
- **γ=0 (mốc):** Inspmeng2019dsreg proposed a dynamic weight adjusting strategy, which associates each training example with a weight in proportion to $(1-p)$, and this weight dynamically changes as training proceeds. This strategy helps to deemphasize confident examples during training as their $p$ approaches the v ...
- **γ=2:** Inspmeng2019dsreg. Question: What is the difference between the proposed DSC loss and the Tversky index? Answer:meng2019dsreg. Question: What is the difference between the proposed DSC loss and the Tversky index? Answer:meng2019dsreg. Question: What is the difference between the proposed DSC loss an ...


# narrativeqa_val — nén 90% — seed 0

| cấu hình | F1 TB | Δ so với γ=0 | câu trả lời khác γ=0 | tốt hơn | kém hơn | khác nhưng hoà |
|---|---|---|---|---|---|---|
| γ=0 (mốc) | 13.34 | | | | | |
| γ=2 | 13.68 | +0.35 | 74/200 (37%) | 16 | 17 | 41 |

## Được lợi nhiều nhất (γ tốt nhất so với mốc)

### Câu #113 — F1: γ=0: 0, γ=2: 67
- **Câu hỏi:** How many years did Valjean serve?
- **Đáp án:** Nineteen years | 19
- **γ=0 (mốc):** 160
- **γ=2:** 19 years

### Câu #24 — F1: γ=0: 0, γ=2: 36
- **Câu hỏi:** Who did the Goths rely on to foretell the future?
- **Đáp án:** They relied on seers and psychics. | Seers
- **γ=0 (mốc):** The Goths
- **γ=2:** The Goths relied on the Gothic Oracle.

### Câu #47 — F1: γ=0: 16, γ=2: 50
- **Câu hỏi:** By what ailment is Christopher's mother plagued?
- **Đáp án:** She is blind. | Blindness
- **γ=0 (mốc):** She is plagainst the old bench, he sat down in the pale sunshine beside the damask rosebush, on which a single flower blossomed out of season.
- **γ=2:** She is plagued by ailment

## Bị thiệt nhiều nhất (γ tệ nhất so với mốc)

### Câu #196 — F1: γ=0: 50, γ=2: 0
- **Câu hỏi:** Where does the Girdlestone firm plan to say that they have discovered diamond mines?
- **Đáp án:** The Ural mountains | Ural Mountains.
- **γ=0 (mốc):** In the Ural
- **γ=2:** In the Uralus

### Câu #142 — F1: γ=0: 35, γ=2: 0
- **Câu hỏi:** What happens after the couples return to their car after it is repaired?
- **Đáp án:** They are attacked and taken prisoner by the Firefly family. | They are attacked and taken prisoner
- **γ=0 (mốc):** The couples are attacked by a group of crazed people.
- **γ=2:** The couples return to their car after it is repaired.

### Câu #41 — F1: γ=0: 100, γ=2: 67
- **Câu hỏi:** What century does this story take place?
- **Đáp án:** The 18th century. | 18th century
- **γ=0 (mốc):** 18th century
- **γ=2:** 18th


# multifieldqa_en_val — nén 90% — seed 0

| cấu hình | F1 TB | Δ so với γ=0 | câu trả lời khác γ=0 | tốt hơn | kém hơn | khác nhưng hoà |
|---|---|---|---|---|---|---|
| γ=0 (mốc) | 27.90 | | | | | |
| γ=2 | 28.67 | +0.77 | 28/50 (56%) | 12 | 10 | 6 |

## Được lợi nhiều nhất (γ tốt nhất so với mốc)

### Câu #34 — F1: γ=0: 0, γ=2: 100
- **Câu hỏi:** What is the security parameter for the AES-256 block cipher?
- **Đáp án:** 172.
- **γ=0 (mốc):** 17256
- **γ=2:** 172

### Câu #8 — F1: γ=0: 4, γ=2: 44
- **Câu hỏi:** Where was Margaret Way born and where did she die?
- **Đáp án:** Margaret Way was born in Brisbane and died in Cleveland, Queensland, Australia.
- **γ=0 (mốc):** Bris a writer Write a summary of the article: The 1996 Summer Olympics, officially known as the Games of the XXVI Olympiadis, were a major international multi-sport event held in Atlanta, Georgia, United States from August 19 to August 28
- **γ=2:** Bris a prolifer and died in Cleveland, Queensland, Australia Title: The Cattleman's Bride Review: The Cattleman's Bride is a romance novel by Margaret Way. It is the first book in the McIvor Sisters Series. Synopsis

### Câu #45 — F1: γ=0: 11, γ=2: 40
- **Câu hỏi:** How does the specific-heat ratio affect the average motion of the bubble?
- **Đáp án:** The specific-heat ratio affects the average motion of the bubble. The bubbles with smaller specific-heat ratios have slower average motion.
- **γ=0 (mốc):** The smaller the specific-heat-ratio
- **γ=2:** The smaller the specific-heat ratio contributes little effects to the average motion.

## Bị thiệt nhiều nhất (γ tệ nhất so với mốc)

### Câu #23 — F1: γ=0: 100, γ=2: 33
- **Câu hỏi:** Who is the program chair of this conference?
- **Đáp án:** Peter Denning.
- **γ=0 (mốc):** Peter Denning
- **γ=2:** Peter Denning - 1990s: 1990s - 2000s: 2000s - 2010s: 2010s - 2010s: 2

### Câu #42 — F1: γ=0: 71, γ=2: 12
- **Câu hỏi:** What is the advantage of decorrelating the data before running the PLS algorithm?
- **Đáp án:** Decorrelating the data before running the PLS algorithm improves the performance of the algorithm.
- **γ=0 (mốc):** The decorrelationship of the data before running the PLS algorithm.
- **γ=2:** The decorrelationship between the data and the covariance matrix.

### Câu #39 — F1: γ=0: 100, γ=2: 75
- **Câu hỏi:** What is the main focus of the research paper?
- **Đáp án:** Nuclear liquid-gas transition in lattice QCD.
- **γ=0 (mốc):** The nuclear liquid-gas transition in lattice QCD
- **γ=2:** The nuclear liquid-gas transition in the strong coupling regime of lattice QCD.

