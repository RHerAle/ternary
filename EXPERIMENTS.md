# Resultados de la Fase 1 (`group256` QAT en `TQ2_0`)

Aquí recogemos el protocolo, los hiperparámetros exactos, las mediciones por lengua, los intervalos de confianza bootstrap y los límites abiertos de las ejecuciones de la Fase 1. Todos los números salen directamente de los ficheros JSON generados durante la evaluación de los GGUF reales.

## Protocolo y entorno

Para que los resultados no queden distorsionados por discrepancias entre PyTorch y `llama.cpp`, primero decuantizamos los pesos del propio fichero `.gguf` y los evaluamos en FP32. El examen que utilizamos es la versión v1.2 de `parametro-golfo` con ventana fija `max_seq_len = 1000` y `prefix_token_id = 1`, y lo acompañamos del conjunto paralelo `FLORES-200` devtest en castellano, catalán, gallego y euskera como medida fuera de dominio.

Realizamos el entrenamiento QAT en una `NVIDIA GeForce RTX 2060 SUPER` de 8192 MiB de VRAM y las mediciones de velocidad en CPU en un `AMD Ryzen 7 5800XT` a 16 hilos con compilación estática AVX2 de `llama.cpp`. Cada tabla de rendimiento sale de un protocolo ABBA intercalado de 5 rondas, lo que nos da 10 ejecuciones por modelo en orden directo e inverso midiendo `pp512`, `tg128` y memoria RSS pico.

Tomamos los datos de `rubenfb23/parametro-golfo-train`, en la revisión `afaac338583a34e7437504a26f2bfb12f7424285`, usando filas que no entraron en el preentrenamiento ni en el examen v1.2. Para `baseline`, con `97 638 912` parámetros, y `Glm4Moe`, con `327 890 944` totales y `44 775 424` activos, usamos esta configuración:

- `baseline` QAT 50M: filas `[500000, 550000)`, es decir `50 050 000` tokens con `seq_len = 1001` y 3125 pasos, `batch_size = 8`, `grad_accum = 2`, escala `l2_opt` con 2 iteraciones, `lr = 1e-4` con decaimiento coseno hasta `0,1`, calentamiento de LR del 5 %, rampa de cristalización `lam` hasta el 30 %, `kl_weight = 0,5`, `kl_topk = 64`, `kl_temp = 1,0`, `chunk_tokens = 256`, `adamw8bit`, AMP `fp16` y semilla `101`. Consumió 4,59 GB de VRAM pico y 7269,2 s, equivalentes a 2 h 01 min y 6885,2 tok/s. Ajustamos 48 capas con `84 934 656` pesos y `331 776` bloques de 256, `zero_frac = 46,41 %`, 0 bloques todo a cero y 0 desbordamientos en FP16; las 25 normas quedaron en FP32 y el embedding de `12 582 912` pesos sin cuantizar.
- `Glm4Moe` QAT 50M: filas `[958720, 1 008 720)`, es decir `50 050 000` tokens con `seq_len = 1001` y 3125 pasos, `batch_size = 4`, `grad_accum = 4`, `--grad-ckpt`, escala `absmean`, `lr = 1e-4` coseno hasta `0,1`, calentamiento de LR del 5 %, rampa de `lam` hasta el 30 %, `kl_weight = 0,5`, `kl_topk = 64`, `kl_temp = 1,0`, `chunk_tokens = 256`, `adamw8bit`, AMP `fp16` y semilla `101`. Consumió 3,99 GB de VRAM pico y 12 888,8 s, equivalentes a 3 h 35 min y 3883,2 tok/s. Ajustamos 1236 capas con `319 291 392` pesos y `1 247 232` bloques de 256, `zero_frac = 31,13 %`, 0 bloques todo a cero y 0 desbordamientos en FP16; los 12 routers y las 49 normas los mantuvimos en FP32.

## Resultados de `baseline` (`GPTNeoX`, 97,6 M)

En la tabla siguiente podemos ver cómo evoluciona el BPB por lengua y el rendimiento en CPU para el modelo denso de referencia:

| Variante | MiB | Examen | ES | CA | GL | EU | FLORES-200 | `pp512` (tok/s) | `tg128` (tok/s) | RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `F16` (ref.) | 211,1 | 1,1688 | 1,0491 | 1,1735 | 1,2297 | 1,3424 | 1,3708 | 4155,3 | 157,0 | 261,5 |
| `Q4_K_M` | 69,3 | 1,1715 | 1,0513 | 1,1765 | 1,2326 | 1,3458 | 1,3718 | 4425,3 | 560,7 | 158,5 |
| `Q2_K` | 46,9 | 1,2076 | 1,0804 | 1,2152 | 1,2702 | 1,3918 | 1,4185 | 4473,1 | 826,2 | 105,0 |
| `imatrix IQ2_XXS` | 35,7 | 1,2769 | 1,1371 | 1,2868 | 1,3459 | 1,4777 | 1,4858 | 4643,2 | 855,3 | 93,9 |
| `naive TQ2_0` | 38,5 | 2,9036 | 2,5402 | 3,0006 | 3,0042 | 3,4329 | 2,8726 | - | - | - |
| `PTQ l2_opt TQ2_0` | - | 1,7870 | 1,5978 | 1,8782 | 1,8807 | 1,9805 | 1,7567 | - | - | - |
| Piloto 2M QAT | - | 1,2665 | 1,1282 | 1,2767 | 1,3347 | 1,4647 | 1,4710 | - | - | - |
| **`50M QAT TQ2_0`** | **38,5** | **1,2115** | **1,0840** | **1,2189** | **1,2732** | **1,3973** | **1,4141** | **4874,4** | **1041,6** | **89,3** |

El fichero `baseline_qat_50m_s101-TQ2_0.gguf` queda en `38,532 MiB` con 48 tensores en `TQ2_0`, 98 en `F32`, 1 en `Q4_K` y 1 en `Q6_K`, y una desviación estándar de 160,6 tok/s en `pp512` y 63,5 tok/s en `tg128`. Cuando lo comparamos con bootstrap pareado de 5000 réplicas y semilla `20261228` frente a `imatrix IQ2_XXS`, nuestro QAT mejora -0,0655 BPB en el examen, con `IC95 [+0,0640, +0,0670]` y `p = 1,0`, y -0,0717 BPB en `FLORES-200`, con `IC95 [+0,0699, +0,0736]` y `p = 1,0`; en euskera la mejora alcanza -0,0803 en el examen y -0,0924 en `FLORES-200`.

Frente a `Q2_K` de `46,9 MiB`, `50M QAT TQ2_0` queda +0,0039 BPB detrás en el examen, pero lo mejoramos en -0,0044 BPB en `FLORES-200` fuera de dominio. También ocupa un 18 % menos, marca el RSS mínimo en 89,3 MiB y genera un 26,1 % más rápido que `Q2_K` y un 21,8 % más rápido que `IQ2_XXS`, es decir, 6,63× más rápido que `F16`.

## Resultados de `Glm4Moe` (#97, 327,9 M totales / 44,8 M activos)

En el modelo MoE el contraste es mucho más marcado porque la cuantización directa de 2 bits colapsa los expertos y el euskera:

| Variante | MiB | Examen | ES | CA | GL | EU | FLORES-200 | `pp512` (tok/s) | `tg128` (tok/s) | RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `F16` (ref.) | 626,4 | 1,0238 | 0,9210 | 1,0202 | 1,0776 | 1,1794 | 1,2399 | 6030,7 | 317,6 | 658,9 |
| `Q4_K_M` | 192,1 | 1,0294 | 0,9257 | 1,0259 | 1,0834 | 1,1864 | 1,2423 | 6928,6 | 1247,7 | 372,8 |
| `Q2_K` | 118,4 | 1,1060 | 0,9852 | 1,1065 | 1,1711 | 1,2822 | 1,3434 | 5366,2 | 1515,6 | 156,8 |
| `imatrix IQ2_XXS` | 86,2 | 1,5941 | 1,3691 | 1,6436 | 1,6693 | 1,9192 | 1,7496 | 5521,1 | 1347,5 | 124,8 |
| `naive TQ2_0` | 86,5 | 3,9178 | 3,6090 | 4,0762 | 4,0485 | 4,2461 | 3,6918 | - | - | - |
| `PTQ l2_opt TQ2_0` | - | 3,0250 | 2,7943 | 3,0644 | 3,0770 | 3,3952 | 2,9959 | - | - | - |
| **`50M QAT TQ2_0`** | **86,5** | **1,1248** | **1,0029** | **1,1278** | **1,1894** | **1,3008** | **1,3559** | **7054,8** | **1779,8** | **119,1** |

El fichero `glm4_moe_qat_50m_s101-TQ2_0.gguf` ocupa `86,470 MiB` con 120 tensores en `TQ2_0`, 73 en `F32` y 1 en `Q6_K`, es decir, con un 0 % de fallback a `Q4_0`. En `FLORES-200` por lengua obtenemos 1,1881 en castellano, 1,4306 en catalán, 1,3870 en gallego y 1,5856 en euskera, y en `tg128` mantenemos una desviación estándar de 19,8 tok/s frente a 322,5 tok/s en `pp512`.

Frente a `naive TQ2_0`, conseguimos recuperar -2,7930 BPB en el examen. Frente a `imatrix IQ2_XXS`, el bootstrap pareado de 5000 réplicas con semilla `20261228` nos da una mejora de -0,4693 BPB en el examen, con `IC95 [+0,4637, +0,4754]` y `p = 1,0`, y de -0,3937 BPB en `FLORES-200`, con `IC95 [+0,3895, +0,3980]` y `p = 1,0`, con caídas aún mayores en euskera de -0,6183 en el examen y -0,5348 en `FLORES-200`.

En velocidad y memoria en CPU, `Glm4Moe` QAT `TQ2_0` supera a todas las alternativas que hemos medido: corre un 32,1 % más rápido que `IQ2_XXS`, un 17,4 % más rápido que `Q2_K`, un 42,6 % más rápido que `Q4_K_M` y 5,60× más rápido que `F16`, reduciendo el RSS en un factor 5,53× frente a `F16`. Si lo comparamos con el `baseline` oficial en `F16` de `211,1 MiB`, 1,1688 en el examen, 1,3708 en `FLORES-200` y 157,0 tok/s, podemos comprobar que este modelo ternario mejora -0,0440 BPB en el examen y -0,0149 BPB en `FLORES-200`, pesa 2,44× menos y genera 11,33× más rápido.

## Parches de conversión en `llama.cpp`

Al exportar los checkpoints de `parametro-golfo` aparecieron tres bloqueos en `conversion/` de `llama.cpp`, los cuales quedan cubiertos de forma idempotente en `scripts/patch_llama_cpp_spanislm.py`:

- `conversion/base.py`: registra la huella `ff652a93b173e4387f89f2a2681b1bf89f1ce4ba7b7247ada30b4ecd9a558259` del pretokenizador ByteLevel BPE `spanislm-16k-baseline` como “gpt-2”.
- `conversion/glm.py`: recurre a `_set_vocab_gpt2()` cuando un tokenizador BPE propio no define `[gMASK]`.
- `conversion/gptneox.py`: emite el tensor `output.weight` cuando `tie_word_embeddings` está activo, ya que el cargador C++ de `gptneox` lo espera de forma explícita.

## Límites y trabajo pendiente

Estos resultados tienen un alcance acotado que conviene dejar claro antes de sacar conclusiones más allá de lo medido:

- No son comparables 1:1 con entrenamientos ternarios desde cero en Minigolfo, porque parten de checkpoints `ck_100` ya convergidos y añaden 50 M de tokens extra de QAT.
- Se ha ejecutado una sola semilla (`101`), por lo que no se conoce aún la varianza entre semillas.
- Falta correr el control en precisión completa (`--mode fp16_control`) con las mismas 50 000 filas, el mismo optimizador y el mismo calendario de LR, para separar cuánto aporta la adaptación a esos 50 M de tokens adicionales.
- Queda pendiente probar la receta en ventana iso-FLOP (`ck_075 -> ck_100`), evaluar el enfriamiento WSD con `weight_decay = 0` en el tramo final y repetir las mejores configuraciones con 3 semillas.
