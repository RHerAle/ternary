# ternary

En esta rama añadimos la cuantización ternaria por bloques de 256 pesos alineada bit a bit con el formato `block_tq2_0` de `llama.cpp`, sin necesidad de insertar capas `SubLN` en el grafo de `GPTNeoXForCausalLM` ni de `Glm4MoeForCausalLM`. También incluimos el entrenamiento con conciencia de cuantización, conocido como QAT, mediante destilación Top-K KL por bloques, el exportador a GGUF con comprobación de errores de respaldo, el evaluador de BPB sobre pesos decuantizados y el script de medición ABBA en CPU.

El código se publica bajo [Apache-2.0](LICENSE) y las aportaciones se rigen por la misma licencia. Se puede consultar [cómo contribuir](CONTRIBUTING.md) y, si se usa un agente para abrir una PR, las [instrucciones para agentes](AGENTS.md).

## Resumen del método

Nuestro objetivo es que el modelo entrenado en PyTorch se empaquete en `TQ2_0` sin perder precisión al pasar a `llama.cpp`. Para ello se siguen cuatro decisiones concretas:

- Alineación 1:1 con `block_tq2_0`, donde cada matriz lineal bidimensional con `in_features % 256 == 0` se cuantiza en bloques de `QK_K = 256` pesos, usando una escala en FP32 con `absmean` o `l2_opt` y cristalización progresiva mediante estimador recto STE. Así no hace falta modificar la arquitectura con `SubLN`.
- Ajuste FP16 bit a bit al exportar, ya que antes de guardar el checkpoint convertimos la escala de cada bloque a `float16` y reconstruimos `W_snap = q_g.to(float16) * alpha_fp16` en `float16` o `float32`, nunca en `bfloat16`. De este modo, el empaquetado de `llama-quantize` en `TQ2_0` no introduce error de decuantización y obtenemos `max_abs_diff = 0.0`.
- Exclusiones explícitas para proteger los componentes sensibles, lo que deja fuera los embeddings `embed_in` y `embed_tokens`, las cabezas de salida `lm_head` y `embed_out`, los routers MoE `Glm4MoeTopkRouter` y `*.mlp.gate` o cualquier capa con `out_features <= 64`, las normas, los sesgos y las capas no múltiplos de 256, todos ellos registrados en el resumen.
- Destilación Top-K KL por bloques de tokens, es decir, calculamos la entropía cruzada en FP32 y la divergencia KL sobre los `K` logits principales del profesor más una cubeta de cola con `chunk_tokens = 256`. De esta forma nunca materializamos el tensor completo de logits `(B * T, V)` en FP32, lo que mantiene la VRAM por debajo de 5 GB en una gráfica de 8 GB.

## Estructura del repositorio

Los ficheros añadidos en esta propuesta se reparten en cuatro carpetas y un documento de experimentos:

- `src/__init__.py`: definición del paquete interno.
- `src/quant_group256.py`: envoltorio STE por bloques de 256, ajuste FP16 bit a bit, `wrap_model_group256` y `unwrap_and_snap_for_export`.
- `src/distill_loss.py`: entropía cruzada y destilación Top-K KL con cola en FP32 por bloques con checkpointing.
- `src/ptq_optimal_tq2.py`: línea base de cuantización tras entrenamiento (PTQ) con búsqueda alternada de umbral óptimo L2.
- `src/train_qat.py`: entrenador secuencial sobre shards Parquet para `qat_group256`, `fp16_control` y `bf16_control`.
- `eval/export_gguf_tq2.py`: conversión de Hugging Face a GGUF F16, cálculo de `imatrix` sobre shards de entrenamiento, cuantización y comprobación contra fallbacks `Q4_0` en `TQ2_0`.
- `eval/eval_gguf_bpb.py`: evaluación de BPB del examen v1.2 y de `FLORES-200` cargando los pesos reales decuantizados desde el GGUF en FP32.
- `eval/bench_llama_abba.py`: ejecución intercalada ABBA en CPU con `llama-bench` para medir `pp512`, `tg128`, RSS pico y tamaño en disco.
- `scripts/patch_llama_cpp_spanislm.py`: parcheador idempotente para `conversion/` en `llama.cpp` con tres arreglos necesarios para `spanislm-16k-baseline`.
- `tests/test_tq2_roundtrip.py`: pruebas de ida y vuelta exacta de `block_tq2_0`, exclusión de routers y PTQ.
- `tests/test_kl_chunked.py`: pruebas de equivalencia en forward y backward de la pérdida KL por bloques.
- `tests/test_gguf_dequant_parity.py`: pruebas de paridad en la decuantización de GGUF y de permutación QKV en `GPTNeoX`.
- `EXPERIMENTS.md`: protocolo completo, hiperparámetros, resultados por lengua, intervalos bootstrap y límites de la Fase 1.

## Uso paso a paso

Primero ejecutamos la batería de pruebas unitarias para confirmar que el redondeo `TQ2_0`, la pérdida KL por bloques y las rutas de exportación pasan sin errores:

```bash
pytest -v tests/
```

Después aplicamos los tres parches necesarios en el clon local de `llama.cpp` para poder convertir checkpoints basados en `spanislm-16k-baseline`, tanto `GPTNeoX` con embeddings atados como `Glm4Moe` sin `[gMASK]`. El mismo script acepta `--check` para comprobar si ya están aplicados sin tocar ningún fichero:

```bash
python scripts/patch_llama_cpp_spanislm.py --llama-dir <ruta_llama_cpp>
python scripts/patch_llama_cpp_spanislm.py --llama-dir <ruta_llama_cpp> --check
```

Si queremos sacar primero la línea base PTQ con umbral óptimo L2 en `TQ2_0`, se ejecuta `ptq_optimal_tq2.py` sobre el checkpoint original:

```bash
python src/ptq_optimal_tq2.py \
  --model <hf_checkpoint_dir> \
  --out <ptq_out_dir>
```

Para la ejecución QAT de 50 M de tokens sobre `baseline` de `97,6 M` de parámetros partiendo de `ck_100` con escala `l2_opt` en 2 iteraciones, utilizamos este comando:

```bash
python src/train_qat.py \
  --model <baseline_ck100_dir> \
  --teacher <baseline_ck100_dir> \
  --tokenizer <baseline_ck100_dir> \
  --data-dir <parametro_golfo_train_dir> \
  --out-dir <out_baseline_qat> \
  --mode qat_group256 --scale-mode l2_opt --l2-iters 2 \
  --start-row 500000 --num-rows 50000 --seq-len 1001 \
  --batch-size 8 --grad-accum 2 --optim adamw8bit --dtype fp16 \
  --lr 1e-4 --min-lr-ratio 0.1 --warmup-frac 0.05 --lam-warmup-frac 0.30 \
  --kl-weight 0.5 --kl-topk 64 --chunk-tokens 256 \
  --seed 101 --save-every 1000 --log-every 100
```

En el caso de `Glm4Moe` `#97`, con `327,9 M` de parámetros totales y `44,8 M` activos, cambiamos a escala `absmean` y activamos `--grad-ckpt` para que quepa holgado en 8 GB de VRAM:

```bash
python src/train_qat.py \
  --model <glm4_moe_ck100_dir> \
  --teacher <glm4_moe_ck100_dir> \
  --tokenizer <glm4_moe_ck100_dir> \
  --data-dir <parametro_golfo_train_dir> \
  --out-dir <out_moe_qat> \
  --mode qat_group256 --scale-mode absmean \
  --start-row 958720 --num-rows 50000 --seq-len 1001 \
  --batch-size 4 --grad-accum 4 --grad-ckpt --optim adamw8bit --dtype fp16 \
  --lr 1e-4 --min-lr-ratio 0.1 --warmup-frac 0.05 --lam-warmup-frac 0.30 \
  --kl-weight 0.5 --kl-topk 64 --chunk-tokens 256 \
  --seed 101 --save-every 1000 --log-every 100
```

Una vez termina el entrenamiento, exportamos el checkpoint ajustado a `TQ2_0` comprobando que no haya fallbacks a `Q4_0`, medimos el BPB real sobre el examen v1.2 y `FLORES-200`, y lanzamos la comparación ABBA en CPU:

```bash
python eval/export_gguf_tq2.py \
  --model <out_dir>/ck_final \
  --name <nombre_modelo> \
  --out-dir <out_dir>/gguf \
  --llama-dir <ruta_llama_cpp> \
  --types TQ2_0

python eval/eval_gguf_bpb.py \
  --gguf <out_dir>/gguf/<nombre_modelo>-TQ2_0.gguf \
  --hf-config-dir <checkpoint_base_dir> \
  --repo <ruta_parametro_golfo> \
  --flores-dir <ruta_flores200> \
  --batch-size 4 \
  --out <eval_out_dir>/<nombre_modelo>_TQ2_0.json

python eval/bench_llama_abba.py \
  --llama-bench <ruta_llama_cpp>/build-cpu/bin/llama-bench \
  --models \
    F16=<ruta_f16.gguf> \
    Q4KM=<ruta_q4km.gguf> \
    Q2K=<ruta_q2k.gguf> \
    IQ2XXS=<ruta_iq2xxs.gguf> \
    QAT_TQ2=<out_dir>/gguf/<nombre_modelo>-TQ2_0.gguf \
  --threads 16 --rounds 5 \
  --out-dir <eval_out_dir>/abba
```

Para generar los baselines de cuantización (`Q4_K_M`, `Q2_K`, `IQ2_XXS`) se puede añadir `--gen-imatrix --data-dir <parametro_golfo_train_dir>` en `eval/export_gguf_tq2.py`, usando solo filas de entrenamiento para no contaminar la evaluación.

## Resumen de resultados de la Fase 1

En la tabla siguiente podemos ver las cifras obtenidas tras 50 M de tokens de QAT post-entrenamiento con una sola semilla, `seed = 101`, sobre los dos modelos nativos evaluados, con mediciones de velocidad en un `AMD Ryzen 7 5800XT` a 16 hilos bajo protocolo ABBA de 5 rondas y 10 medidas por variante. El desglose por lengua, los intervalos de confianza y las limitaciones están en [EXPERIMENTS.md](EXPERIMENTS.md):

| Modelo | Variante | Tamaño (MiB) | BPB examen | BPB FLORES-200 | `pp512` (tok/s) | `tg128` (tok/s) | RSS pico (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|
| `baseline` (97,6 M) | `F16` | 211,1 | 1,1688 | 1,3708 | 4155,3 | 157,0 | 261,5 |
| `baseline` (97,6 M) | `Q4_K_M` | 69,3 | 1,1715 | 1,3718 | 4425,3 | 560,7 | 158,5 |
| `baseline` (97,6 M) | `Q2_K` | 46,9 | 1,2076 | 1,4185 | 4473,1 | 826,2 | 105,0 |
| `baseline` (97,6 M) | `imatrix IQ2_XXS` | 35,7 | 1,2769 | 1,4858 | 4643,2 | 855,3 | 93,9 |
| `baseline` (97,6 M) | `naive TQ2_0` | 38,5 | 2,9036 | 2,8726 | - | - | - |
| `baseline` (97,6 M) | **`50M QAT TQ2_0`** | **38,5** | **1,2115** | **1,4141** | **4874,4** | **1041,6** | **89,3** |
| `Glm4Moe` (#97) | `F16` | 626,4 | 1,0238 | 1,2399 | 6030,7 | 317,6 | 658,9 |
| `Glm4Moe` (#97) | `Q4_K_M` | 192,1 | 1,0294 | 1,2423 | 6928,6 | 1247,7 | 372,8 |
| `Glm4Moe` (#97) | `Q2_K` | 118,4 | 1,1060 | 1,3434 | 5366,2 | 1515,6 | 156,8 |
| `Glm4Moe` (#97) | `imatrix IQ2_XXS` | 86,2 | 1,5941 | 1,7496 | 5521,1 | 1347,5 | 124,8 |
| `Glm4Moe` (#97) | `naive TQ2_0` | 86,5 | 3,9178 | 3,6918 | - | - | - |
| `Glm4Moe` (#97) | **`50M QAT TQ2_0`** | **86,5** | **1,1248** | **1,3559** | **7054,8** | **1779,8** | **119,1** |

Hay que tener en cuenta que estas ejecuciones no compiten en la clasificación general de Minigolfo, ya que añaden 50 M de tokens tras el checkpoint `ck_100`. Aun así, nos muestran que el QAT por bloques de 256 evita el colapso de `Glm4Moe` en 2 bits y permite correr a 1779,8 tok/s en CPU con 119,1 MiB de RAM.

## Atribución de datos y modelos base

Los shards de entrenamiento y los modelos de partida provienen de repositorios públicos fijados a su revisión exacta:

- Dataset `rubenfb23/parametro-golfo-train` (revisión `afaac338583a34e7437504a26f2bfb12f7424285`), que agrupa FineWeb-2 (ODC-BY), FineWiki y Wikipedia (CC BY-SA 4.0) y boletines oficiales españoles (art. 13 TRLPI).
- Modelo base `baseline`: `rubenfb23/parametro-golfo-baseline` (revisión `c189f59ea71dba6ea6024bca417bad80d575182a`).
- Modelo base `Glm4Moe` (#97): `Champikch/minigolfo-glm4-moe-32e-normuon` (revisión `b3d49c96854177a391c4fb1b8d3054dd33753924`).
