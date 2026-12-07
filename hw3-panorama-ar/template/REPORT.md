# HW3 — отчёт

ФИО: Гайфуллин Альфит

Окружение измерений: Linux x86_64, Intel Core i5-5250U, Python 3.13.5, OpenCV 4.13.0, NumPy 2.3.5. В CLI используется 2 потока OpenCV; при запуске установлен `OPENBLAS_NUM_THREADS=1`.Seed RANSAC — 0.

## Панорама

Основная серия: шесть собственных фотографий двора `data/panorama/frame0.jpg`–`frame5.jpg`, 960×1280 px, последовательная съёмка с ориентировочным перекрытием 70%. Итог — `out/panorama.png` (3241×3472 px, W×H). Дополнительная визуализация с центральным кадром в качестве системы координат — `out/panorama_center.png` (2253×1842 px). Результат библиотечного Stitcher — `out/stitcher.png` (1617×1157 px).

| Пара | Детектор/ratio/порог | Матчей | Инлаеров % | Средняя ошибка репроекции px |
|---|---|---:|---:|---:|
| 1 → 0 | SIFT / 0.75 / 3 px | 634 | 73.03 | 0.752 |
| 2 → 1 | SIFT / 0.75 / 3 px | 650 | 69.23 | 0.853 |
| 3 → 2 | SIFT / 0.75 / 3 px | 693 | 76.48 | 0.841 |
| 4 → 3 | SIFT / 0.75 / 3 px | 735 | 85.58 | 1.199 |
| 5 → 4 | SIFT / 0.75 / 3 px | 618 | 65.70 | 0.862 |

Метрики сохранены в `out/panorama.json`. Выбран SIFT (L2, до 1600 ключевых точек), поскольку он устойчив к изменению масштаба и поворота, а в ночных кадрах много повторяющихся окон. Ratio test 0.75 отбрасывает неоднозначные соответствия; порог RANSAC 3 px допускает небольшие ошибки локализации. ORB (Hamming, до 3000 точек) доступен как альтернатива. В RANSAC используются четыре пары, до 500 итераций для панорамы (до 150 для AR), адаптивное завершение по доле инлаеров с целевой вероятностью 0.999 и минимумом 20 итераций, если это позволяет лимит. Модель выбирается по максимальному числу инлаеров, при равенстве — по меньшей сумме ошибок; затем уточняется собственным DLT.

DLT строит матрицу 2N×9. Нормализация Хартли переносит центроид в начало координат и масштабирует точки до среднего расстояния √2, благодаря чему координаты в уравнениях имеют сопоставимый порядок величины и SVD численно устойчивее. Вектор из последней строки Vᵀ преобразуется в матрицу 3×3. Денормализация: H = T_dst⁻¹ H_norm T_src, затем деление на H[2,2]. Вырожденные наборы отбрасываются по рангу.

Контроль DLT проведён на всех трёх точных наборах `../sample_data/case*/correspondences.json`: норма Фробениуса разности с OpenCV findHomography(method=0) составила 3.223×10⁻¹⁵ в каждом случае, меньше 10⁻⁶. Результаты — `out/case1/dlt.json`, `out/case2/dlt.json`, `out/case3/dlt.json`.

Гомография пары отображает кадр i в кадр i−1. Накопление H_i = H_(i−1) H_(i→i−1) переводит кадры в систему первого изображения. Проекции четырёх углов каждого кадра определяют общий холст; перенос по минимальным координатам обеспечивает неотрицательные индексы. Маски покрытия строятся варпом массива единиц, поэтому чёрные пиксели изображения не считаются пустыми. Вес каждого кадра — расстояние от пикселя до границы его области покрытия (distance transform); итоговый цвет — нормированная взвешенная сумма. Feathering плавно смешивает яркость соседних кадров, но не исправляет геометрические несовпадения.

В основной серии фасад, окна, дорожка и детские конструкции визуально совмещаются; резкого стыка по яркости на общем виде не заметно. На снегу есть локальное размытие, а правый край сильно растянут: накопленные плоские гомографии отображают широкую сцену на плоскость первого кадра. Чёрные треугольники по краям — отсутствие покрытия, а не дефект маски. В варианте `--center` накопленные преобразования дополнительно переводятся в систему среднего кадра, что уменьшает растяжение, не меняя попарные оценки H. Stitcher успешно завершился со статусом 0 (`out/stitcher.json`); его результат компактнее, менее растянут и визуально лучше сохраняет пропорции здания, хотя верхние и нижние границы также имеют пустые области. Библиотечный алгоритм использован только для сравнения, а не вместо собственной реализации.

### Серия с параллаксом

Собственная серия с параллаксом ещё не снята и в полученных исходниках отсутствует. Поэтому отдельная панорама, её метрики и наблюдения не приводятся как выполненные. Теоретически при переносе камеры близкие и далёкие объекты смещаются по-разному; одна плоская H не может одновременно совместить разные глубины. RANSAC обычно выбирает доминирующую плоскость, а на других объектах feathering может дать двоение, полупрозрачные контуры и размытие. Для завершения эксперимента поместить кадры в `data/parallax/` и выполнить команды ниже, затем добавить таблицу метрик и описание фактически наблюдаемых дефектов.

## AR

Исходное фото книги — `data/reference.jpg`; `data/reference.png` — выпрямленная обложка 500×800 px, полученная из четырёх вручную выбранных углов исходного фото с помощью собственного DLT и warpPerspective. Это ограничивает накладку плоскостью обложки, а не окружающим столом. Текстура `data/texture.png` — синтетическая текстура курса, совпадающая с `../sample_data/case1/texture.png`. Исходное собственное видео — `data/input.mp4`, 720×1280 px, 30 FPS, 740 кадров (24.667 с).

Для каждого кадра используется SIFT, ratio 0.75, порог RANSAC 3 px, seed 0. Для ускорения детекция выполняется на изображениях с максимальной стороной 640 px, координаты возвращаются к исходному разрешению; дескрипторы опоры вычисляются один раз. Для AR дополнительно проверяются минимум 8 инлаеров, доля инлаеров ≥25%, выпуклость, ориентация и допустимая площадь проекции. Текстура масштабируется до размера опоры, варпится вместе с маской и накладывается с opacity=0.8. При потере цели предыдущая H сбрасывается, накладка не рисуется.

| Видео/камера | Разрешение/длина | alpha | FPS всего цикла | Кадров с целью % | RMS дрожания углов px |
|---|---|---:|---:|---:|---:|
| Без сглаживания, `out/ar_raw.mp4` | 720×1280 / 24.667 с | 1 | 8.592 | 92.03 (681/740) | 0.5121 |
| Со сглаживанием, `out/ar.mp4` | 720×1280 / 24.667 с | 0.4 | 8.498 | 92.03 (681/740) | 0.3583 |

Для оценки использован почти неподвижный начальный фрагмент кадров 0–119 (4 секунды). Для четырёх углов вычислено RMS = sqrt(mean(||p_t,k − p_(t−1),k||²)), усреднение по 119 последовательным парам кадров и четырём углам, в пикселях исходного видео. Обе серии имеют 119 валидных переходов; траектории и значения сохранены в `out/ar_raw_metrics.json` и `out/ar_metrics.json`. FPS включает чтение, поиск соответствий, оценку H, наложение и запись; GUI не использовался. Это скорость вычислений, а не частота кадров выходного видео (30 FPS).

Сглаживание применяется к проекциям углов: q_t = (1−alpha)q_(t−1) + alpha p_t, затем из четырёх сглаженных углов восстанавливается H собственным DLT. RMS уменьшилось на 30.0%. При движении камеры EMA даёт задержку: для равномерного движения установившееся отставание равно (1−alpha)/alpha = 1.5 кадра (примерно 50 мс при 30 FPS, теоретическая задержка сглаживания, не измерение общей задержки системы). При alpha=1 такой задержки нет, но дрожание больше. При выходе книги из кадра накладка исчезает; например, кадры 586–639 (19.53–21.30 с) не отслеживаются, кадр 640 снова имеет валидную цель. Всего 59 кадров без надёжной локализации; обе настройки дают одинаковую долю найденных кадров. При возврате цели EMA стартует с новой H. На наклонённых кадрах текстура следует перспективе обложки, при быстром перемещении сглаженная накладка может отставать.

## Воспроизведение

Одна конфигурация для проверки на чужих данных: SIFT, ratio=0.75, threshold=3 px, seed=0, alpha=0.4, opacity=0.8; параметры одинаковы для трёх открытых примеров. Закрытые примеры проверяющего недоступны.

Запуск из каталога `template/`:

```powershell
python -m pip install -r requirements.txt
python -m pytest tests -q
python -c "import cv2,numpy as np; from panorama import read_image,write_image,dlt; src=np.float64([[230,236],[714,216],[732,1024],[214,1022]]); dst=np.float64([[0,0],[499,0],[499,799],[0,799]]); write_image('data/reference.png',cv2.warpPerspective(read_image('data/reference.jpg'),dlt(src,dst),(500,800)))"
python panorama.py panorama data/panorama/frame0.jpg data/panorama/frame1.jpg data/panorama/frame2.jpg data/panorama/frame3.jpg data/panorama/frame4.jpg data/panorama/frame5.jpg -o out/panorama.png > out/panorama.json
python panorama.py panorama data/panorama/frame0.jpg data/panorama/frame1.jpg data/panorama/frame2.jpg data/panorama/frame3.jpg data/panorama/frame4.jpg data/panorama/frame5.jpg --center -o out/panorama_center.png > out/panorama_center.json
python -c "import cv2,json,sys; from panorama import read_image,write_image; cv2.setNumThreads(2); s,img=cv2.Stitcher_create(cv2.Stitcher_PANORAMA).stitch([read_image(p) for p in sys.argv[2:]]); print(json.dumps(dict(status=int(s),shape=list(img.shape)) if s==0 else dict(status=int(s)))); write_image(sys.argv[1],img) if s==0 else None" out/stitcher.png data/panorama/frame0.jpg data/panorama/frame1.jpg data/panorama/frame2.jpg data/panorama/frame3.jpg data/panorama/frame4.jpg data/panorama/frame5.jpg > out/stitcher.json
python panorama.py ar data/reference.png data/texture.png --source data/input.mp4 -o out/ar_raw.mp4 --alpha 1 --stationary 0 120 --metrics out/ar_raw_metrics.json > out/ar_raw.json
python panorama.py ar data/reference.png data/texture.png --source data/input.mp4 -o out/ar.mp4 --alpha 0.4 --stationary 0 120 --metrics out/ar_metrics.json > out/ar.json
```

Контрольные примеры (PowerShell):

```powershell
foreach ($c in @('case1','case2','case3')) {
    New-Item -ItemType Directory -Force "out/$c" | Out-Null
    python panorama.py dlt-check "../sample_data/$c/correspondences.json" > "out/$c/dlt.json"
    python panorama.py panorama "../sample_data/$c/frame0.png" "../sample_data/$c/frame1.png" "../sample_data/$c/frame2.png" "../sample_data/$c/frame3.png" -o "out/$c/panorama.png" > "out/$c/panorama.json"
    python panorama.py ar "../sample_data/$c/reference.png" "../sample_data/$c/texture.png" --source "../sample_data/$c/clip.mp4" -o "out/$c/ar.mp4" > "out/$c/ar.json"
}
```

| Пример | Норма Фробениуса | Панорама H×W | Минимальная доля инлаеров | Максимальная средняя ошибка, px | AR найдено/всего |
|---|---:|---|---:|---:|---:|
| case1 | 3.223e-15 | 182×701 | 99.33% | 0.00124 | 12/12 |
| case2 | 3.223e-15 | 182×700 | 99.77% | 0.00169 | 12/12 |
| case3 | 3.223e-15 | 182×700 | 99.18% | 0.00443 | 12/12 |

После добавления серии с параллаксом (при четырёх кадрах; при большем количестве перечислить остальные по порядку):

```powershell
python panorama.py panorama data/parallax/frame0.jpg data/parallax/frame1.jpg data/parallax/frame2.jpg data/parallax/frame3.jpg -o out/parallax.png > out/parallax.json
python -c "import cv2,json,sys; from panorama import read_image,write_image; cv2.setNumThreads(2); s,img=cv2.Stitcher_create(cv2.Stitcher_PANORAMA).stitch([read_image(p) for p in sys.argv[2:]]); print(json.dumps(dict(status=int(s),shape=list(img.shape)) if s==0 else dict(status=int(s)))); write_image(sys.argv[1],img) if s==0 else None" out/parallax_stitcher.png data/parallax/frame0.jpg data/parallax/frame1.jpg data/parallax/frame2.jpg data/parallax/frame3.jpg > out/parallax_stitcher.json
```

Тесты: `14 passed in 0.35s` (`out/tests.txt`). Исходные тесты и CI сохранены, без изменений. Все открытые примеры соответствуют допускам курса; это не гарантия прохождения закрытых примеров. Камера/GUI не проверялись, для локального запуска доступна команда `python panorama.py ar data/reference.png data/texture.png --source 0 --display`. Ограничения: слабая текстура, повторяющиеся детали, сильный параллакс, размытие, окклюзия, накопление ошибок H; большая перспектива растягивает край панорамы.

Источники: собственные изображения и видео в `data/`; текстура и контрольные наборы из `../sample_data/` (источник и SHA-256 в `../sample_data/manifest.json`); исходные требования `README.md`, `rubric.md`; остальные изображения, видео и JSON в `out/` получены указанными командами.
