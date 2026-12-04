# Додаток А. Програмний код

Повний вихідний код: https://github.com/vitalik203/bionic-hand-emg-gestures
(версія з коміту `f9af81d`, гілка `feature/preprocess-features-baseline`).

**Таблиця А.1 — Ключові модулі програмної реалізації**

| № | Компонент | Призначення | Файл, рядки |
|---|---|---|---|
| 1 | `resample_uniform` | Перехід на рівномірну часову сітку методом утримання попереднього значення; відліки в пропусках довших за `max_gap_ms` отримують службову мітку | `emg_data.py`, 90–136 |
| 2 | `make_windows` | Нарізання запису на вікна з перекриттям; мітка вікна — найчастіша мітка його відліків | `emg_data.py`, 221–288 |
| 3 | `EMGStreamEmulator` | Програвання запису як потоку вікон у (прискореному) реальному часі | `emg_stream.py`, 58–175 |
| 4 | `CausalWindowFilter` | Каузальне фільтрування послідовних вікон, що перекриваються: для нового вікна фільтруються лише останні `step` відліків | `emg_stream.py`, 178–219 |
| 5 | `EMGCNN` | Одновимірна згорткова мережа: Conv1d → ReLU → MaxPool1d (2–3 блоки) → Flatten або GlobalAvgPool → Dropout → Linear | `models/cnn.py`, 58–101 |
| 6 | `mock_predictions.csv` | Приклад вихідного потоку розпізнавача (`timestamp`, `gesture_id`, `confidence`) | `results/mock_predictions.csv` |
| 7 | `mock_predictions_meta.json` | Параметри потоку: частота, довжина вікна, крок, сегменти по піддослідних | `results/mock_predictions_meta.json` |
