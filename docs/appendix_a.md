# Додаток А. Програмний код

**Лістинг А.1 — Рівномірна передискретизація сигналу** (`resample_uniform`, файл `emg_data.py`, рядки 90–136)

```python
def resample_uniform(
    time_ms: np.ndarray,
    signals: np.ndarray,
    labels: np.ndarray,
    fs: float = UCI_FS_HZ,
    max_gap_ms: float = 100.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Переводить запис на рівномірну сітку методом утримання попереднього значення.

    Утримання (а не інтерполяція) відповідає тому, як дані вже записані у
    файлі: значення між оновленнями повторюються. Відліки сітки всередині
    пропуску, довшого за ``max_gap_ms``, отримують мітку :data:`BOUNDARY_LABEL`.

    Args:
        time_ms: час відліків у мс, строго зростає, форма ``[T]``.
        signals: сигнали ``[T, C]``.
        labels: мітки ``[T]``.
        fs: частота сітки, Гц.
        max_gap_ms: найбільший пропуск, який ще заповнюється утриманням.

    Returns:
        ``(signals [M, C], labels [M])`` на сітці ``time_ms[0] + k * 1000 / fs``.

    Raises:
        ValueError: при невідповідності форм, порожньому записі, fs <= 0 або
            нестрого зростаючому часі.
    """
    time_ms = np.asarray(time_ms, dtype=np.float64)
    if fs <= 0:
        raise ValueError("fs має бути додатною")
    if time_ms.ndim != 1 or len(time_ms) == 0:
        raise ValueError("time_ms має бути непорожнім одновимірним масивом")
    if signals.shape[0] != len(time_ms) or labels.shape[0] != len(time_ms):
        raise ValueError("time_ms, signals і labels мають однакову довжину по осі часу")
    if np.any(np.diff(time_ms) <= 0):
        raise ValueError("time_ms має строго зростати")

    step = 1000.0 / fs
    n = int(np.floor((time_ms[-1] - time_ms[0]) / step + 1e-9)) + 1
    grid = time_ms[0] + np.arange(n) * step
    idx = np.searchsorted(time_ms, grid + 1e-9, side="right") - 1

    out_labels = labels[idx].astype(np.int64, copy=True)
    gap_after = np.append(np.diff(time_ms), 0.0)
    in_gap = (gap_after[idx] > max_gap_ms) & (grid > time_ms[idx] + 1e-9)
    out_labels[in_gap] = BOUNDARY_LABEL
    return signals[idx], out_labels
```

**Лістинг А.2 — Формування вікон** (`make_windows`, файл `emg_data.py`, рядки 221–288)

```python
def make_windows(
    signals: np.ndarray,
    labels: np.ndarray,
    fs: float,
    win_ms: float = 200.0,
    step_ms: float = 50.0,
    ignore_labels: Iterable[int] = (),
    drop_transitions: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Нарізає рівномірний запис на вікна з перекриттям.

    Мітка вікна — найчастіша мітка його відліків (при рівності — менша).
    За замовчуванням вікна, у яких мітка змінюється, відкидаються; тоді мітка
    вікна просто збігається з міткою всіх його відліків. Вікна з відліками
    :data:`BOUNDARY_LABEL` відкидаються завжди.

    Args:
        signals: ``[T, C]`` на рівномірній сітці з частотою ``fs``.
        labels: ``[T]`` цілі мітки.
        fs: частота дискретизації, Гц.
        win_ms: довжина вікна, мс.
        step_ms: крок між початками вікон, мс.
        ignore_labels: мітки, вікна з якими відкидаються (напр. ``(0,)``).
        drop_transitions: відкидати вікна зі зміною мітки.

    Returns:
        ``(X [N, win, C], y [N] int64)``, де ``win = round(win_ms * fs / 1000)``.

    Raises:
        ValueError: при невідповідності форм або вікні/кроці коротшому за відлік.
    """
    signals = np.asarray(signals)
    labels = np.asarray(labels)
    if signals.ndim != 2:
        raise ValueError("signals має форму [час, канали]")
    if labels.ndim != 1 or labels.shape[0] != signals.shape[0]:
        raise ValueError("labels має форму [час] і ту саму довжину, що signals")
    if fs <= 0:
        raise ValueError("fs має бути додатною")
    win = int(round(win_ms * fs / 1000.0))
    step = int(round(step_ms * fs / 1000.0))
    if win < 1 or step < 1:
        raise ValueError("win_ms і step_ms мають давати щонайменше один відлік")

    n_time, n_ch = signals.shape
    if n_time < win:
        return np.empty((0, win, n_ch), dtype=signals.dtype), np.empty(0, dtype=np.int64)

    starts = np.arange(0, n_time - win + 1, step)
    lw = sliding_window_view(labels, win)[starts]  # [N, win]

    if drop_transitions:
        keep = np.all(lw == lw[:, :1], axis=1)
        y = lw[:, 0].astype(np.int64)
    else:
        classes = np.unique(labels)
        counts = (lw[:, :, None] == classes[None, None, :]).sum(axis=1)
        y = classes[np.argmax(counts, axis=1)].astype(np.int64)
        keep = np.ones(len(starts), dtype=bool)

    keep &= ~np.any(lw == BOUNDARY_LABEL, axis=1)
    ignore = np.asarray(list(ignore_labels), dtype=np.int64)
    if ignore.size:
        keep &= ~np.isin(y, ignore)

    sw = sliding_window_view(signals, win, axis=0)  # [T-win+1, C, win]
    X = np.ascontiguousarray(sw[starts[keep]].transpose(0, 2, 1))
    return X, y[keep]
```

**Лістинг А.3 — Емулятор потоку ЕМГ** (`EMGStreamEmulator`, файл `emg_stream.py`, рядки 58–175)

```python
class EMGStreamEmulator:
    """Програє запис як потік вікон у (прискореному) реальному часі."""

    def __init__(
        self,
        record: np.ndarray,
        fs: float,
        win_ms: float = 200.0,
        step_ms: float = 50.0,
        speed: float = 1.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Args:
            record: запис ``[час, канали]``.
            fs: частота дискретизації запису, Гц.
            win_ms, step_ms: довжина вікна і крок, мс.
            speed: прискорення (10 — у 10 разів швидше за реальний час).
            clock, sleep: годинник і функція очікування (підмінюються в тестах).

        Raises:
            ValueError: при неправильній формі, fs/speed ≤ 0 або вікні, довшому за запис.
        """
        record = np.asarray(record)
        if record.ndim != 2:
            raise ValueError("record має форму [час, канали]")
        if fs <= 0 or speed <= 0:
            raise ValueError("fs і speed мають бути додатними")
        self.win = int(round(win_ms * fs / 1000.0))
        self.step = int(round(step_ms * fs / 1000.0))
        if self.win < 1 or self.step < 1:
            raise ValueError("вікно і крок мають містити щонайменше один відлік")
        if record.shape[0] < self.win:
            raise ValueError(f"запис ({record.shape[0]} відліків) коротший за вікно ({self.win})")
        self.record, self.fs, self.speed = record, float(fs), float(speed)
        self._clock, self._sleep = clock, sleep
        self._running = threading.Event()   # встановлено = не на паузі
        self._running.set()
        self._stopped = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._paused_at: Optional[float] = None
        self._paused_total = 0.0

    @property
    def n_windows(self) -> int:
        """Кількість вікон, які дасть запис."""
        return (self.record.shape[0] - self.win) // self.step + 1

    @property
    def is_paused(self) -> bool:
        """Чи потік на паузі."""
        return not self._running.is_set()

    @property
    def is_stopped(self) -> bool:
        """Чи потік зупинено."""
        return self._stopped.is_set()

    def pause(self) -> None:
        """Ставить потік на паузу (час потоку зупиняється)."""
        if not self.is_paused:
            self._paused_at = self._clock()
            self._running.clear()

    def resume(self) -> None:
        """Продовжує потік після паузи."""
        if self.is_paused:
            self._paused_total += self._clock() - (self._paused_at or self._clock())
            self._paused_at = None
            self._running.set()

    def stop(self) -> None:
        """Зупиняє потік; генератор завершиться, у черзу піде ``None``."""
        self._stopped.set()
        self._running.set()  # розблокувати очікування на паузі

    def windows(self) -> Iterator[StreamWindow]:
        """Генератор вікон у реальному часі з урахуванням ``fs`` і ``speed``."""
        t0 = self._clock()
        self._paused_total = 0.0
        for k in range(self.n_windows):
            start = k * self.step
            end = start + self.win
            t_stream = end / self.fs
            while True:
                if self._stopped.is_set():
                    return
                if self.is_paused:
                    self._running.wait(timeout=0.05)
                    continue
                remaining = t0 + self._paused_total + t_stream / self.speed - self._clock()
                if remaining <= 0:
                    break
                self._sleep(min(remaining, 0.05))
            yield StreamWindow(k, start, end, t_stream, self._clock(), self.record[start:end])
        self._stopped.set()

    def start(self, maxsize: int = 0) -> "queue.Queue[Optional[StreamWindow]]":
        """Запускає потік у фоновому треді й повертає чергу вікон (``None`` — кінець)."""
        if self._thread is not None:
            raise RuntimeError("потік уже запущено")
        q: "queue.Queue[Optional[StreamWindow]]" = queue.Queue(maxsize=maxsize)

        def run() -> None:
            try:
                for w in self.windows():
                    q.put(w)
            finally:
                q.put(None)

        self._thread = threading.Thread(target=run, name="EMGStreamEmulator", daemon=True)
        self._thread.start()
        return q

    def join(self, timeout: Optional[float] = None) -> None:
        """Чекає завершення фонового треду (після :meth:`start`)."""
        if self._thread is not None:
            self._thread.join(timeout)
```

**Лістинг А.4 — Причинний віконний фільтр** (`CausalWindowFilter`, файл `emg_stream.py`, рядки 178–219)

```python
class CausalWindowFilter:
    """Каузальний фільтр для послідовних вікон, що перекриваються з кроком ``step``.

    Перше вікно фільтрується повністю (стан фільтра ініціалізується його першим
    відліком). Для кожного наступного вікна фільтруються лише останні ``step``
    відліків, а решта береться з буфера вже відфільтрованих. Вікна мають іти
    підряд: якщо вікно не продовжує попереднє, кидається ``ValueError``.
    """

    def __init__(self, fs: float, n_channels: int, win: int, step: int, **design_kw) -> None:
        """Args:
            fs: частота дискретизації, Гц.
            n_channels: кількість каналів.
            win, step: довжина вікна і крок у відліках.
            **design_kw: параметри :func:`emg_preprocess.design_sos`.
        """
        if not 1 <= step <= win:
            raise ValueError("потрібно 1 ≤ step ≤ win")
        self.win, self.step, self.n_channels = int(win), int(step), int(n_channels)
        self._filter = StreamingFilter(fs, n_channels, **design_kw)
        self._raw: Optional[np.ndarray] = None
        self._filtered: Optional[np.ndarray] = None

    def reset(self) -> None:
        """Скидає стан (наступне вікно вважається першим)."""
        self._filter.reset()
        self._raw = self._filtered = None

    def process(self, window: np.ndarray) -> np.ndarray:
        """Повертає відфільтроване вікно ``[win, канали]`` (float64)."""
        w = np.asarray(window, dtype=np.float64)
        if w.shape != (self.win, self.n_channels):
            raise ValueError(f"очікувалось вікно {(self.win, self.n_channels)}, отримано {w.shape}")
        if self._raw is None:
            self._filtered = self._filter.process(w)
        else:
            if not np.array_equal(w[:-self.step], self._raw[self.step:]):
                raise ValueError("вікно не продовжує попереднє з кроком step; викличте reset()")
            new = self._filter.process(w[-self.step:])
            self._filtered = np.concatenate([self._filtered[self.step:], new])
        self._raw = w
        return self._filtered.copy()
```

**Лістинг А.5 — Архітектура 1D-CNN** (`EMGCNN`, файл `models/cnn.py`, рядки 58–101)

```python
class EMGCNN(nn.Module):
    """[Conv1d → ReLU → MaxPool1d] × (2–3) → (Flatten | GlobalAvgPool) → Dropout → Linear."""

    def __init__(self, cfg: CNNConfig = CNNConfig()) -> None:
        """Args:
            cfg: параметри архітектури.

        Raises:
            ValueError: якщо блоків не 2–3, ядро парне або вікно закоротке для всіх MaxPool.
        """
        super().__init__()
        if not 2 <= len(cfg.conv_channels) <= 3:
            raise ValueError("потрібно 2–3 згорткові блоки")
        if cfg.kernel_size % 2 == 0:
            raise ValueError("kernel_size має бути непарним (щоб padding зберігав довжину)")
        if cfg.pooling not in ("flatten", "gap"):
            raise ValueError(f"невідомий pooling: {cfg.pooling}")
        if cfg.flat_len() < 1:
            raise ValueError(f"вікно {cfg.win_len} закоротке для {len(cfg.conv_channels)} MaxPool")
        self.cfg = cfg
        layers = []
        in_ch = cfg.n_channels
        for out_ch in cfg.conv_channels:
            layers += [
                nn.Conv1d(in_ch, out_ch, kernel_size=cfg.kernel_size, padding=cfg.kernel_size // 2),
                nn.ReLU(),
                nn.MaxPool1d(kernel_size=2),
            ]
            in_ch = out_ch
        self.features = nn.Sequential(*layers)
        if cfg.pooling == "gap":
            head = [nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(cfg.dropout), nn.Linear(in_ch, cfg.n_classes)]
        else:
            head = [nn.Flatten(), nn.Dropout(cfg.dropout), nn.Linear(in_ch * cfg.flat_len(), cfg.n_classes)]
        self.classifier = nn.Sequential(*head)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Args:
            x: ``[N, канали, час]``.

        Returns:
            Логіти ``[N, класи]``.
        """
        return self.classifier(self.features(x))
```

**Лістинг А.6 — Метадані mock-прогнозу** (`results/mock_predictions_meta.json`)

```json
{
  "csv": "mock_predictions.csv",
  "fs": 200.0,
  "win_len": 40,
  "step_samples": 10,
  "filter": "causal (emg_stream.CausalWindowFilter), reset between subjects",
  "segments": [
    {
      "subject": 2,
      "series": 1,
      "t_start": 0.0,
      "t_end": 74.525,
      "n_windows": 1487
    },
    {
      "subject": 3,
      "series": 1,
      "t_start": 74.525,
      "t_end": 133.3,
      "n_windows": 1172
    },
    {
      "subject": 9,
      "series": 1,
      "t_start": 133.3,
      "t_end": 198.49,
      "n_windows": 1300
    },
    {
      "subject": 14,
      "series": 1,
      "t_start": 198.49,
      "t_end": 253.16,
      "n_windows": 1090
    },
    {
      "subject": 15,
      "series": 1,
      "t_start": 253.16,
      "t_end": 308.445,
      "n_windows": 1102
    },
    {
      "subject": 35,
      "series": 1,
      "t_start": 308.445,
      "t_end": 360.435,
      "n_windows": 1036
    }
  ],
  "n_rows": 7187,
  "labeled_windows": 2083,
  "accuracy_on_labeled_windows": 0.8113298127700432
}
```

**Лістинг А.7 — Фрагмент `results/mock_predictions.csv`** (перші 10 рядків; усього 7187 рядків даних)

```csv
timestamp,gesture_id,confidence
0.2,1,0.9997
0.25,1,0.9997
0.3,1,0.9992
0.35,1,0.999
0.4,1,0.9993
0.45,1,0.9995
0.5,1,0.9999
0.55,1,0.9999
0.6,1,0.9998
0.65,1,0.9997
```
