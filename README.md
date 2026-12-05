# automulticam

Automatyczny montaż koncertów multicam z Premiere Pro. Program analizuje każdą kamerę
(ostrość, ekspozycja, drgania, ruch na scenie), wykrywa beat w miksie audio i składa
sekwencję z ujęć 2–8 s, tnąc w rytm muzyki. Wynik to plik XML, który importujesz z powrotem do Premiere.

## Instalacja (Windows)

Wszystko, łącznie z ffmpeg, instaluje się tylko w wirtualnym środowisku (venv) w folderze programu.

1. Python 3.11+ z [python.org](https://www.python.org/downloads/) (zaznacz „Add to PATH”).
2. W folderze repo:

   ```
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -e .
   ```

   ffmpeg przychodzi z pakietem `imageio-ffmpeg` (do venv). Jeśli wolisz własny ffmpeg, podaj `--ffmpeg C:\ścieżka\ffmpeg.exe`.

Aktualizacja: `git pull` (przy `pip install -e .` nie trzeba nic reinstalować, chyba że zmienią się zależności, wtedy znowu `pip install -e .`).

## Użycie

### Który plik eksportować

Jeśli kamery leżą po prostu na zwykłych ścieżkach (bez multicamu), wyeksportuj tę sekwencję od razu (krok 5).

Premiere **pomija klipy multicam** przy eksporcie do Final Cut Pro XML. Jeśli wyeksportujesz sekwencję montażową
(tę z jedną warstwą z klipem multicam), w XML-u nie będzie kamer. Trzeba wyeksportować to, co jest *w środku* multicamu:

1. W panelu Project kliknij prawym na klip multicam (ten, który leży na osi czasu) i wybierz **Open in Timeline**.
   Zobaczysz wszystkie kamery jedna nad drugą (V1, V2, …) i audio pod spodem.
2. Zaznacz wszystko (Ctrl+A) i skopiuj (Ctrl+C).
3. Utwórz nową, zwykłą sekwencję (File › New › Sequence, te same ustawienia co projekt), wklej (Ctrl+V) na początek osi czasu.
4. Sprawdź, czy pod kamerami jest finalny miks. Jeśli nie, dołóż go na A1 i ustaw w synchronie.
5. Z tą nową sekwencją zaznaczoną wybierz **File › Export › Final Cut Pro XML…**.

Kopiowanie do nowej sekwencji jest potrzebne, bo sama sekwencja źródłowa multicam też bywa pomijana przy eksporcie.

### Uruchomienie

1. Uruchom:

   ```
   automulticam "D:\Koncerty\koncert.xml"
   ```

2. W Premiere: **File › Import** pliku `koncert_auto.xml`. Pojawi się sekwencja „… AUTO”: każda kamera
   na swojej ścieżce, pocięta w tych samych miejscach. Widoczne (włączone) jest tylko wybrane ujęcie, reszta jest
   wyłączona. **Żeby podmienić ujęcie**, zaznacz włączony klip i ten z innej kamery w tym samym miejscu i wciśnij Shift+E
   (Enable). Z `--layout flat` dostaniesz same wybrane ujęcia na V1.
3. `koncert_auto_shots.csv` zawiera listę ujęć z oceną, co przydaje się przy strojeniu.

Analiza jest zapisywana w `.automulticam_cache`, więc ponowne uruchomienie z innymi ustawieniami trwa kilka sekund.

### Przydatne opcje

| Opcja | Co robi |
|---|---|
| `--min-shot 8 --max-shot 10` | długość ujęć w sekundach (domyślnie 2–8) |
| `--config moje.json` | wagi i ustawienia (wzór: `config.example.json`) |
| `--audio miks.wav --audio-offset 0` | miks z osobnego pliku, jeśli nie ma go w sekwencji |
| `--sequence "Nazwa"` | wybór sekwencji, gdy w XML jest ich kilka |
| `--remap D:/Footage=E:/Footage` | gdy pliki zostały przeniesione na inny dysk |
| `--clear-cache` | usuń zapamiętaną analizę i licz od nowa |
| `--no-beats` | tnij bez patrzenia na muzykę |

W `camera_bias` w configu możesz faworyzować kamery, np. `"V1": 0.5` dla głównego planu ogólnego.

## Uwagi: jak ma się zachowywać

### Plik `uwagi.txt`

Połóż obok XML-a plik `uwagi.txt` (albo `koncert_uwagi.txt`, albo wskaż go przez `--uwagi plik.txt`).
Wielkość liter i polskie znaki nie mają znaczenia. Przykład:

```
# kamery (cały koncert)
V1 = plan ogólny, max 20%
V2 = wokalista, ulubiona
V3 +
V4 = słaba, tylko gdy nie ma innej
V5 = min 10%

# fragmenty (czas na osi sekwencji, m:ss albo h:mm:ss)
12:30-13:10 V3            tylko kamera 3 (bez przełączania)
20:00-21:15 bez V5        bez kamery 5
35:10-36:00 bez cięć      trzymaj jedno ujęcie
40:00-44:30 szybko        krótsze ujęcia (albo: wolno)
1:02:00-1:03:00 V2+       w tym fragmencie częściej V2
```

Słowa, które działają przy kamerach: `ulubiona`, `główna`, `więcej`, `+`, `++` (częściej);
`słaba`, `unikaj`, `mniej`, `rzadziej`, `-`, `--` (rzadziej); `tylko gdy nie ma innej` / `awaryjna`;
`gdy nikt nie śpiewa` / `gdy nie ma wokalisty` (np. perkusja między zwrotkami, wymaga `--ai`);
`max 20%`, `min 10%` (udział w całym montażu). Reszta to opis dla Ciebie.
Program na starcie wypisuje, jak zrozumiał każdą linijkę; linie z `NIE ROZUMIEM` zostały pominięte.

### Markery w Premiere

Te same polecenia można wpisać w nazwę markera na sekwencji (klawisz M, potem podwójne kliknięcie na markerze).
Ustaw markerowi długość (Duration) na cały fragment. Marker bez długości działa do następnego markera, maks. 30 s.
Przykłady nazw: `V3`, `bez V5`, `bez cięć`, `szybko`, `wolno`, `V2+`.
Markery muszą być na sekwencji, którą eksportujesz (nie na klipach). `--bez-markerow` je wyłącza.

## Tryb AI (lokalny model, opcjonalny)

Z opcją `--ai` lokalny model CLIP (ViT-B/32, ok. 600 MB, pobierany raz do folderu `models/` w folderze programu)
ocenia, co jest w kadrze: wokalista, gitarzysta, perkusja, plan ogólny, publiczność, ale też ciemny/nieostry kadr,
pusta scena, sufit, czyjeś plecy. Dobre kadry dostają punkty, złe tracą. Nic nie wychodzi poza Twój komputer.

Wymaga Pythona **3.10–3.14** (dla 3.15 nie ma jeszcze bibliotek AI). Instalacja w venv:

```
pip install -e .[ai-gpu]     # karta NVIDIA (CUDA instaluje się do venv)
pip install -e .[ai]         # bez karty NVIDIA, na procesorze
```

Jeśli przy `[ai-gpu]` program pisze, że karta graficzna nie ruszyła (np. `CUDA failure 801`), wpisz `nvidia-smi`.
Pokaże model karty, wersję sterownika i najwyższą obsługiwaną wersję CUDA. Najczęstsza przyczyna to za stary sterownik:
zaktualizuj go (GeForce Experience / nvidia.com). Alternatywa bez CUDA, przez DirectX 12 (działa na każdej karcie):

```
pip uninstall -y onnxruntime-gpu onnxruntime
pip install -e .[ai-dml]
```

Razem z `--ai` działa też **wykrywanie śpiewu**: detektor twarzy (YuNet, 0,2 MB) znajduje największą twarz w kadrze
i porównuje okolice ust co 0,25 s, odejmując ruch całej głowy. Ruszające się usta na zbliżeniu dają kamerze bonus,
więc montaż częściej pokazuje osobę, która właśnie śpiewa. Działa na zbliżeniach i planach średnich, na planie ogólnym
twarze są za małe. W CSV kolumna `spiew` (0–1) pokazuje, ile było śpiewu w ujęciu. Strojenie w configu:
`w_singing` (waga, domyślnie 1.5) i `sing_threshold` (czułość, domyślnie 0.25, mniej = czulej).
`--bez-spiewu` wyłącza tę część.

Uruchomienie: `automulticam koncert.xml --ai`. W `_shots.csv` kolumna `ai_widac` mówi, co model widział w każdym ujęciu.
Kamery już przeanalizowane bez `--ai` zostaną przeliczone raz jeszcze (model potrzebuje obrazu).
Wagi i opisy kadrów można zmienić w configu (`w_vision`, `vision_prompts`) bez ponownej analizy wideo.

## Jak to działa

1. **Analiza obrazu**: ffmpeg dekoduje każdą kamerę w 320×180, 4 klatki/s. Dla każdej klatki liczone są:
   ostrość (wariancja Laplasjanu, w odniesieniu do typowej ostrości tej kamery), prześwietlenia i niedoświetlenia,
   drgania (globalne przesunięcie obrazu) oraz ruch w kadrze.
2. **Beat**: detekcja onsetów (spectral flux) i tracker beatów oparty na programowaniu dynamicznym,
   z lokalnym tempem, bo każdy utwór ma inne.
3. **Wybór ujęć**: programowanie dynamiczne po kandydatach na cięcia (beaty, a w ciszy siatka co 0,5 s).
   Maksymalizuje sumę ocen z karą za każde cięcie, bonusem za cięcie na beat i karą za powrót A-B-A.
   Kamera bez materiału w danym miejscu praktycznie nie może zostać wybrana.

## Ograniczenia MVP

- Premiere nie pozwala skryptom przełączać kątów w klipie multicam, więc wynik to zwykłe ścieżki z cięciami, a nie multicam.
- Przejścia i zagnieżdżone sekwencje w sekwencji źródłowej są pomijane.

## Testy

```
pip install .[dev]
pytest
```

Testy generują syntetyczne nagranie z 3 kamer (jedna nieostra w części, jedna z dziurą i prześwietleniem) z klikiem 120 BPM.
