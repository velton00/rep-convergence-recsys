# Сходимость представлений нейросетей на примере рекомендательных систем

Код, тексты и результаты ВКР «Сходимость представлений нейросетей разных архитектур,
модальностей и задач на примере рекомендательных систем»
(В. А. Талменев, Центральный университет, научный трек).

Гипотеза платоновского представления (Huh et al., 2024) утверждает, что с ростом масштаба
модели разных архитектур и модальностей приходят к похожим представлениям. В работе она
проверяется на рекомендательных моделях, которые учатся по истории взаимодействий
пользователей с товарами, — матричном разложении (BPR), Item2Vec и SASRec на MovieLens-1M, —
и на языковых моделях BLOOMZ и Qwen2.5, которые читают описания тех же фильмов.

## Статья и слайды

- [Статья](tex/article.pdf): постановка задачи, протокол сравнения представлений
  (калибровка мер, поправка на шум, линейка окон совместной встречаемости), воспроизведение
  базового эксперимента и вычислительный эксперимент на MovieLens-1M.
- [Слайды](tex/slides.pdf) к докладу; слайд с проверками надёжности, убранный из доклада, —
  в [`tex/slide_reliability.tex`](tex/slide_reliability.tex).
- [Работа на одном слайде](tex/onepage.pdf).
- Исходники: [`tex/article.tex`](tex/article.tex), [`tex/slides.tex`](tex/slides.tex),
  [`tex/onepage.tex`](tex/onepage.tex), список литературы [`tex/refs.bib`](tex/refs.bib).

## Результаты

### Базовый эксперимент: WIT-1024

Mutual k-NN (k = 10) между языковыми моделями BLOOMZ и моделями зрения DINOv2
на 1024 парах WIT, лучшая пара слоёв:

| Языковая модель | DINOv2-S | DINOv2-B | DINOv2-L | DINOv2-G |
|-----------------|---------:|---------:|---------:|---------:|
| BLOOMZ-560m     |    0,087 |    0,100 |    0,104 |    0,106 |
| BLOOMZ-1b1      |    0,094 |    0,102 |    0,111 |    0,113 |
| BLOOMZ-1b7      |    0,097 |    0,108 |    0,114 |    0,117 |
| BLOOMZ-3b       |    0,098 |    0,112 |    0,117 |    0,121 |
| BLOOMZ-7b1      |    0,106 |    0,116 |    0,128 |    0,131 |

Случайный уровень k/(n − 1) ≈ 0,0098, на перемешанных парах получено 0,009–0,011.
Выравнивание растёт с размером обеих моделей во всех парах; для сравнения,
у Koepke et al. (2026) для OpenLLaMA-3B и DINOv2-B — 0,135.

### MovieLens-1M

Калиброванная мера mutual k-NN (k = 10), среднее по трём запускам; подробности, все рисунки
и проверки надёжности — в статье.

| Что проверялось | Результат |
|-----------------|-----------|
| Согласие архитектур при d = 64 | копии одной модели 0,40–0,62; MF–Item2Vec 0,21, MF–SASRec 0,21, Item2Vec–SASRec 0,37; нормированное согласие (с поправкой на шум) 0,43–0,61 |
| Объём данных | от 10 до 100 % пользователей согласие Item2Vec–SASRec растёт с 0,22 до 0,46 (2492 фильма); нормированное согласие — с 0,34–0,54 до 0,47–0,66, в основном до 25 % |
| Окна моделей | максимум профиля: MF — вся история, Item2Vec — окно 20, SASRec — окно 10; расстояние между окнами повышает R² с 0,77 до 0,86, но размерности моделей дают 0,88–0,92, и вместе с ними окно добавляет не больше 0,006 |
| Вмешательства | SASRec на историях со случайным порядком: нормированное согласие с MF 0,64, с исходным SASRec 0,35 (без нормировки доля общих соседей с MF 0,22, CKA с MF 0,53 → 0,76); Item2Vec с ростом окна обучения: с MF 0,41 → 0,72 |
| Разные пользователи | на одном разбиении пользователей на две группы разные архитектуры сохраняют 89–95 % согласия, копии одной модели — 67–73 % |
| Языковые модели | у Qwen2.5 при усреднении по токенам сходство с рекомендательными моделями растёт с размером: по названию и году с 0,03 до 0,08 от 0,5 до 14 млрд параметров; профили текста ближе всего ко всей истории, как у MF |

![Профили моделей на линейке окон](results/movielens/figures/window_fingerprint.png)

## Структура проекта

```
rep-convergence-recsys/
├── src/repconv/
│   ├── metrics.py        mutual k-NN, подготовка признаков, контроль на перемешанных парах
│   ├── similarity.py     меры из ReSi (mutual k-NN, rank similarity, CKA, Прокруст)
│   │                     и калибровка перестановками с выбором слоёв
│   ├── features.py       признаки языковых моделей и моделей зрения по слоям, bits-per-byte
│   ├── data.py           загрузка WIT-1024
│   ├── movielens.py      MovieLens-1M: последовательности по времени, leave-one-out, описания
│   ├── recmodels.py      MF (BPR), Item2Vec, SASRec; Recall@10 и NDCG@10 по всем фильмам
│   ├── pmi.py            эталонная PMI по совместным оценкам (по людям и по окну)
│   ├── analysis.py       усечение до главных направлений, центр профиля, поправка на шум, R²
│   ├── texts.py          описания фильмов: название, жанры, сюжет (The Movies Dataset), рейтинг
│   ├── plotting.py       график выравнивания в стиле статьи или слайдов
│   └── utils.py          очистка памяти GPU и кэша весов
├── scripts/
│   ├── run_wit1024.py    базовый эксперимент: признаки, выравнивание, таблица, график
│   ├── make_figures.py   рисунки для tex/ по готовой таблице
│   ├── run_movielens.py  основной эксперимент: обучение, признаки описаний, сравнения
│   ├── movielens_extra.py  доли пользователей, векторы без нейросети, линейка окон, усечение
│   ├── run_views.py      окна Item2Vec, порядок SASRec, две половины пользователей
│   ├── views_analysis.py, views_figures.py  сравнения и рисунки этого запуска
│   ├── run_llm.py        языковые модели Qwen2.5 на линейке окон PMI и рекомендательных моделей
│   ├── llm_figures.py    рисунки запуска языковых моделей
│   └── movielens_figures.py  рисунки и сводная таблица основного эксперимента
├── notebooks/
│   ├── wit1024_kaggle.ipynb
│   ├── movielens_kaggle.ipynb
│   ├── views_kaggle.ipynb
│   └── llm_kaggle.ipynb
├── results/movielens/    основной запуск на MovieLens-1M и его рисунки
├── results/views/        вмешательства: окна, порядок, половины пользователей
├── results/llm/          языковые модели Qwen2.5 на линейке окон
├── results/wit1024/      результаты запуска на Kaggle (2 × NVIDIA T4)
│   ├── alignment.csv     все пары моделей: выравнивание, контроль, лучшие слои, bpb
│   ├── sanity_check.csv  мера на синтетических данных с известным ответом
│   ├── summary.json
│   └── figures/
├── tests/
├── notes/                план статьи и что в ней проверено
└── tex/                  статья и слайды (LaTeX), refs.bib, рисунки
```

## Установка

Python 3.10+:

```bash
git clone https://github.com/velton00/rep-convergence-recsys.git
cd rep-convergence-recsys
pip install -e ".[dev]"
```

## Запуск эксперимента

```bash
python scripts/run_wit1024.py --out results/wit1024
```

Нужны две GPU по 16 ГБ или одна на 24 ГБ (BLOOMZ-7b1 в fp16 занимает около 14 ГБ) и около 16 ГБ
свободного диска: веса каждой модели удаляются после использования, флаг `--keep-weights`
это отключает. Признаки сохраняются в `results/wit1024/features`, поэтому прерванный запуск
продолжается с той модели, на которой остановился. Набор моделей задаётся флагами `--llm`
и `--lvm`, например:

```bash
python scripts/run_wit1024.py --out results/test \
    --llm bigscience/bloomz-560m --lvm vit_small_patch14_dinov2.lvd142m
```

### На Kaggle

1. File → Import Notebook → `notebooks/wit1024_kaggle.ipynb`.
2. Settings → Accelerator → GPU T4 x2, Settings → Internet → On.
3. Save Version → Save & Run All. Ноутбук клонирует этот репозиторий; если вместо этого
   добавить архив проекта через Add Input → Upload, он возьмёт код из `/kaggle/input`.
   Через час в Output появится `wit1024_results.zip`.

## Основной эксперимент: MovieLens-1M

Скрипт `scripts/run_movielens.py` выполняет три этапа, и каждый продолжает работу с того места,
где остановился.

1. **Обучение.** MF (BPR), Item2Vec и SASRec учатся с нуля для размеров представления 16–256,
   трёх seed и долей пользователей 10–100 %. Взаимодействия упорядочены по времени: последний
   фильм пользователя идёт в тест, предпоследний — в валидацию. Качество — Recall@10 и NDCG@10
   при ранжировании всех фильмов. Векторы фильмов сохраняются в `embeddings/`.
2. **Языковые модели.** Описания фильмов вида «The Terminator (1984). Genres: Action, Sci-Fi,
   Thriller.» кодируются BLOOMZ 560m–7b1 на всех слоях, как подписи в базовом эксперименте.
3. **Сравнения.** Для каждой пары представлений считаются четыре меры из разных семейств
   бенчмарка [ReSi](https://arxiv.org/abs/2408.00531): mutual k-NN, rank similarity, линейное
   CKA и ортогональный Прокруст (k = 10, косинусная близость). Каждая мера калибруется
   перестановками строк, и максимум по парам слоёв берётся заново в каждой перестановке.
   Сравниваются рекомендательные модели между собой, в том числе копии с другим seed, с ядром
   PMI по совместным оценкам и с языковыми моделями. Отдельно mutual k-NN считается на
   случайных подвыборках из 500–2000 фильмов.

```bash
python scripts/run_movielens.py --data data --out results/movielens --fractions 0.1 0.25 0.5 1.0
python scripts/movielens_figures.py results/movielens results/movielens/figures
```

Полная сетка с языковыми моделями считается несколько часов на T4; для Kaggle есть
`notebooks/movielens_kaggle.ipynb`, он запускается так же, как ноутбук базового эксперимента.
Без GPU языковые модели пропускаются флагом `--llm` без аргументов, а последовательности SASRec
укорачиваются флагом `--max-len 50`; так получен пилот в `results/movielens_pilot`.

Набор MovieLens-1M скачивается с сайта GroupLens при первом запуске; условия использования
описаны на https://grouplens.org/datasets/movielens/, сами данные в репозиторий не входят.

В `similarity.csv` каждая строка — одна пара представлений и одна мера: `score` — значение на
лучшей паре слоёв, `null` и `null_std` — среднее и разброс того же максимума на перемешанных
парах, `calibrated = score − null`, `z` — отличие от контроля в стандартных отклонениях,
`layer_a` и `layer_b` — лучшие слои.

### Пилот на CPU

Пилот без языковых моделей на настоящем MovieLens-1M: 3416 фильмов, у которых не меньше
5 оценок, 6040 пользователей, по два seed; SASRec обучался на последовательностях длиной 50
и не дольше 12 минут на запуск. Сходство — откалиброванное mutual k-NN, случайный уровень
k/(n − 1) ≈ 0,003:

| Модель   |   d | NDCG@10 | Сходство с PMI | Копия с другим seed |
|----------|----:|--------:|---------------:|--------------------:|
| MF       |  16 |   0,031 |          0,242 |               0,450 |
| MF       | 256 |   0,032 |          0,346 |               0,389 |
| Item2Vec |  16 |   0,022 |          0,190 |               0,623 |
| Item2Vec | 256 |   0,035 |          0,157 |               0,500 |
| SASRec   |  32 |   0,141 |          0,180 |               0,451 |
| SASRec   | 128 |   0,161 |          0,171 |               0,515 |

Разные архитектуры похожи друг на друга на 0,19–0,29, примерно вдвое меньше, чем копии одной
модели. Сходство MF с PMI растёт с размером представления, у Item2Vec и SASRec — нет; лучшая
по качеству модель, SASRec, к PMI не ближе остальных. Все размеры и меры — в
`results/movielens_pilot/figures/summary.csv` и `similarity.csv`.

![Сходство с PMI в зависимости от размера представления](results/movielens_pilot/figures/pmi_vs_dim.png)

### Дополнительные сравнения основного запуска

`scripts/movielens_extra.py` по сохранённым векторам считает сравнения, которых нет
в основном запуске: согласие моделей при разной доле пользователей, векторы описаний без
нейросети, линейку окон (сходство с PMI по окнам от 1 до всей истории) и усечение моделей
до 16 или 32 главных направлений. Работает на CPU за несколько минут.

```bash
python scripts/movielens_extra.py --data data --results results/movielens
python scripts/movielens_figures.py results/movielens results/movielens/figures
```

## Вмешательства: окна, порядок, половины пользователей

`scripts/run_views.py` обучает 48 моделей при d = 64: Item2Vec с окном от 1 до всей
истории при одинаковом числе пар на эпоху, SASRec на последних 10 и 50 фильмах и на историях
в случайном порядке, а также MF, Item2Vec и SASRec на двух непересекающихся половинах
пользователей. Обучение идёт около двух часов на T4 (`notebooks/views_kaggle.ipynb`),
сравнения и рисунки считаются на CPU:

```bash
python scripts/run_views.py --data data --out results/views
python scripts/views_analysis.py --data data --views results/views --main results/movielens
python scripts/views_figures.py results/views results/movielens results/views/figures
```

## Языковые модели на линейке окон

`scripts/run_llm.py` кодирует пять вариантов описания фильма (название с годом; с жанрами;
со статистикой оценок — средним баллом и числом оценок; с сюжетом из The Movies Dataset;
с сюжетом и статистикой оценок) моделями Qwen2.5 от 0,5 до 14 млрд параметров в адаптированном
шаблоне PromptEOL на всех слоях двумя способами (среднее по токенам описания и последний
токен) и сравнивает их с PMI по окнам и с моделями двух прошлых запусков. Расчёт идёт около
1,5 часа на 2 × T4 (`notebooks/llm_kaggle.ipynb`); нужны векторы прошлых запусков и набор
[The Movies Dataset](https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset).
Сюжеты сопоставляются с фильмами через `links.csv` (сначала TMDB, затем IMDb); в текущем
запуске три сопоставления ошибочны (Finding North, The Wife, Romance), их нужно исправить
при следующем расчёте.

```bash
python scripts/run_llm.py --data data --movies-dataset <папка с links.csv и movies_metadata.csv> \
    --previous results/movielens results/views --out results/llm
python scripts/llm_figures.py results/llm results/llm/figures
```

## Рисунки, статья и слайды

Рисунки базового эксперимента строит `make_figures.py`; остальные рисунки статьи и слайдов —
копии PDF из `results/*/figures` (рисунки основного запуска — с префиксом `movielens_`).

```bash
python scripts/make_figures.py results/wit1024/alignment.csv tex/figures
cd tex
latexmk -pdf article.tex
latexmk -pdf slides.tex
latexmk -pdf onepage.tex
```

Без latexmk: pdfLaTeX → BibTeX → pdfLaTeX → pdfLaTeX. Для Overleaf достаточно загрузить
папку `tex/`.

## Тесты

```bash
pytest
ruff check .
```

Тесты не требуют GPU и сети. Мера сверяется с полным перебором и со случаями, где ответ
известен заранее; на синтетических данных она даёт те же значения, что и код авторов
в запуске на Kaggle. Извлечение признаков проверяется на маленьких случайных моделях,
в том числе на то, что дополнение коротких подписей не меняет их представления.

## Литература

Основные источники; полный список с выходными данными — в [`tex/refs.bib`](tex/refs.bib).

1. Huh M., Cheung B., Wang T., Isola P. [Position: The Platonic Representation Hypothesis](https://arxiv.org/abs/2405.07987) // ICML, 2024.
2. Maniparambil M. et al. [Do Vision and Language Encoders Represent the World Similarly?](https://arxiv.org/abs/2401.05224) // CVPR, 2024.
3. Sharma P. et al. [A Vision Check-up for Language Models](https://arxiv.org/abs/2401.01862) // CVPR, 2024.
4. Zhai J. et al. [Actions Speak Louder than Words: Trillion-Parameter Sequential Transducers for Generative Recommendations](https://arxiv.org/abs/2402.17152) // ICML, 2024.
5. Kang W.-C., McAuley J. [Self-Attentive Sequential Recommendation](https://arxiv.org/abs/1808.09781) // ICDM, 2018.
6. Sun F. et al. [BERT4Rec: Sequential Recommendation with Bidirectional Encoder Representations from Transformer](https://arxiv.org/abs/1904.06690) // CIKM, 2019.
7. Lenc K., Vedaldi A. [Understanding Image Representations by Measuring Their Equivariance and Equivalence](https://arxiv.org/abs/1411.5908) // CVPR, 2015.
8. Bansal Y., Nakkiran P., Barak B. [Revisiting Model Stitching to Compare Neural Representations](https://arxiv.org/abs/2106.07682) // NeurIPS, 2021.
9. Moschella L. et al. [Relative Representations Enable Zero-Shot Latent Space Communication](https://arxiv.org/abs/2209.15430) // ICLR, 2023.
10. Dravid A., Gandelsman Y., Efros A. A., Shocher A. [Rosetta Neurons: Mining the Common Units in a Model Zoo](https://arxiv.org/abs/2306.09346) // ICCV, 2023.
11. Merullo J., Castricato L., Eickhoff C., Pavlick E. [Linearly Mapping from Image to Text Space](https://arxiv.org/abs/2209.15162) // ICLR, 2023.
12. Jha R., Zhang C., Shmatikov V., Morris J. X. [Harnessing the Universal Geometry of Embeddings](https://arxiv.org/abs/2505.12540) // arXiv, 2025.
13. Balestriero R., LeCun Y. [Proving and Improving the Platonic Representation Hypothesis with JEPAs](https://arxiv.org/abs/2610.39302) // arXiv, 2026.
14. Hou Y. et al. [Towards Universal Sequence Representation Learning for Recommender Systems](https://arxiv.org/abs/2206.05941) // KDD, 2022.
15. Li J. et al. [Text Is All You Need: Learning Language Representations for Sequential Recommendation](https://arxiv.org/abs/2305.13731) // KDD, 2023.
16. Yuan Z. et al. [Where to Go Next for Recommender Systems? ID- vs. Modality-based Recommender Models Revisited](https://arxiv.org/abs/2303.13835) // SIGIR, 2023.
17. Sheng L. et al. [Language Representations Can be What Recommenders Need: Findings and Potentials](https://arxiv.org/abs/2407.05441) // ICLR, 2025.
18. Koepke A. S., Zverev D., Ginosar S., Efros A. A. [Back into Plato's Cave: Examining Cross-modal Representational Convergence at Scale](https://arxiv.org/abs/2604.18572) // arXiv, 2026.
19. Gröger F., Wen S., Brbić M. [Revisiting the Platonic Representation Hypothesis: An Aristotelian View](https://arxiv.org/abs/2602.14486) // ICML, 2026.
20. Davari M. et al. [Reliability of CKA as a Similarity Measure in Deep Learning](https://arxiv.org/abs/2210.16156) // ICLR, 2023.
21. Collins L. et al. [Exploiting ID-Text Complementarity via Ensembling for Sequential Recommendation](https://arxiv.org/abs/2512.17820) // arXiv, 2025.
22. Iana A., Glavaš G., Paulheim H. [Peeling Back the Layers: An In-Depth Evaluation of Encoder Architectures in Neural News Recommenders](https://arxiv.org/abs/2410.01470) // INRA, 2024.
23. Lin C. et al. [Dreaming User Multimodal Representation Guided by The Platonic Representation Hypothesis for Micro-Video Recommendation](https://arxiv.org/abs/2410.03538) // arXiv, 2024.
24. Barkan O., Koenigstein N. [Item2Vec: Neural Item Embedding for Collaborative Filtering](https://arxiv.org/abs/1603.04259) // MLSP, 2016.
25. Kornblith S., Norouzi M., Lee H., Hinton G. [Similarity of Neural Network Representations Revisited](https://arxiv.org/abs/1905.00414) // ICML, 2019.
26. van den Oord A., Li Y., Vinyals O. [Representation Learning with Contrastive Predictive Coding](https://arxiv.org/abs/1807.03748) // arXiv, 2018.
27. Levy O., Goldberg Y. [Neural Word Embedding as Implicit Matrix Factorization](https://proceedings.neurips.cc/paper/2014/hash/b78666971ceae55a8e87efb7cbfd9ad4-Abstract.html) // NeurIPS, 2014.
28. Ainsworth S. K., Hayase J., Srinivasa S. [Git Re-Basin: Merging Models modulo Permutation Symmetries](https://arxiv.org/abs/2209.04836) // ICLR, 2023.
29. Radford A. et al. [Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020) // ICML, 2021.
30. Oquab M. et al. [DINOv2: Learning Robust Visual Features without Supervision](https://arxiv.org/abs/2304.07193) // TMLR, 2024.
31. Abdou M. et al. [Can Language Models Encode Perceptual Structure Without Grounding? A Case Study in Color](https://arxiv.org/abs/2109.06129) // CoNLL, 2021.
32. Klabunde M., Schumacher T., Strohmaier M., Lemmerich F. [Similarity of Neural Network Models: A Survey of Functional and Representational Measures](https://arxiv.org/abs/2305.06329) // ACM Computing Surveys, 2025.
33. Sucholutsky I. et al. [Getting Aligned on Representational Alignment](https://arxiv.org/abs/2310.13018) // TMLR, 2025.
34. Xie X. et al. [Contrastive Learning for Sequential Recommendation](https://arxiv.org/abs/2010.14395) // ICDE, 2022.
35. Zhang Y. et al. [CoLLM: Integrating Collaborative Embeddings into Large Language Models for Recommendation](https://arxiv.org/abs/2310.19488) // arXiv, 2023.
36. Liao J. et al. [LLaRA: Large Language-Recommendation Assistant](https://arxiv.org/abs/2312.02445) // SIGIR, 2024.
37. Rajput S. et al. [Recommender Systems with Generative Retrieval](https://arxiv.org/abs/2305.05065) // NeurIPS, 2023.
38. Srinivasan K. et al. [WIT: Wikipedia-based Image Text Dataset for Multimodal Multilingual Machine Learning](https://arxiv.org/abs/2103.01913) // SIGIR, 2021.
39. Muennighoff N. et al. [Crosslingual Generalization through Multitask Finetuning](https://aclanthology.org/2023.acl-long.891) // ACL, 2023.
40. Harper F. M., Konstan J. A. [The MovieLens Datasets: History and Context](https://doi.org/10.1145/2827872) // ACM TiiS, 2015.
41. Klabunde M. et al. [ReSi: A Comprehensive Benchmark for Representational Similarity Measures](https://arxiv.org/abs/2408.00531) // ICLR, 2025.
42. Di Palma D. et al. [Do LLMs Memorize Recommendation Datasets? A Preliminary Study on MovieLens-1M](https://arxiv.org/abs/2505.10212) // arXiv, 2025.
43. Qwen Team. [Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115) // arXiv, 2024.
44. Banik R. [The Movies Dataset](https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset) // Kaggle, 2017.
45. Rendle S. et al. [BPR: Bayesian Personalized Ranking from Implicit Feedback](https://arxiv.org/abs/1205.2618) // UAI, 2009.
46. Mikolov T. et al. [Distributed Representations of Words and Phrases and their Compositionality](https://arxiv.org/abs/1310.4546) // NeurIPS, 2013.
47. Levy O., Goldberg Y., Dagan I. [Improving Distributional Similarity with Lessons Learned from Word Embeddings](https://aclanthology.org/Q15-1016) // TACL, 2015.
48. Jiang T. et al. [Scaling Sentence Embeddings with Large Language Models](https://aclanthology.org/2024.findings-emnlp.181) // Findings of EMNLP, 2024.
49. Spearman C. [The Proof and Measurement of Association between Two Things](https://doi.org/10.2307/1412159) // The American Journal of Psychology, 1904.
50. Kingma D. P., Ba J. [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980) // ICLR, 2015.

Код и данные:

- код авторов гипотезы — [minyoungg/platonic-rep](https://github.com/minyoungg/platonic-rep);
- WIT-1024 — [minhuh/prh](https://huggingface.co/datasets/minhuh/prh), ревизия `wit_1024`;
- MovieLens — [grouplens.org/datasets/movielens](https://grouplens.org/datasets/movielens/);
- описания сюжетов — [The Movies Dataset](https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset).
