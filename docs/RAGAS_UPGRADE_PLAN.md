# RAGAs Yükseltme Planı: 0.3.9 → 0.4.4

**Durum:** Onay bekliyor. Onay verilmeden uygulamaya başlanmayacak.
**Tarih:** 2026-12-23

## 0.4.4'te değişenler (paket incelenerek tespit edildi)

1. **Vertex AI import sorunu çözülmüş.** `ragas/llms/base.py` artık `ChatVertexAI` modülünü `try/except` ile isteğe bağlı yüklüyor. Bu yüzden `backend/_ragas_compat.py` içindeki sahte modül (stub) gereksiz hale geliyor. Aynı dosyadaki Windows asyncio düzeltmeleri kalmalı.
2. **Eski API hâlâ çalışıyor ama "deprecated".** Kapsamdakiler: `evaluate()`, `LangchainLLMWrapper`, `LangchainEmbeddingsWrapper`, `ragas.metrics` içindeki eski sınıflar (`Faithfulness`, `ResponseRelevancy`, `LLMContextPrecisionWithReference`, `LLMContextRecall`). Hepsi uyarı veriyor, hiçbiri silinmemiş.
3. **Yeni metrikler `evaluate()` ile kullanılamıyor.** `ragas.metrics.collections` altındaki `Faithfulness`, `AnswerRelevancy`, `ContextPrecisionWithReference` ve `ContextRecall` sınıfları `evaluate()` ile değil, her örnek için `ascore()` çağrılarak kullanılıyor.
4. **Dil uyarlaması değişti.** Yeni metriklerde `adapt_prompts`/`set_prompts` yok. Bunun yerine her prompt nesnesinin kendi `adapt(target_language, llm)` metodu var.
5. **Testset tarafı değişmedi.** `TestsetGenerator` hâlâ `BaseRagasLLM` ve `LangchainLLMWrapper` kullanıyor.
6. **Bağımlılık değişikliği.** `pip install --dry-run` çıktısına göre ek olarak `huggingface_hub-1.33.0` kurulacak. Bu, reranker'ın kullandığı `sentence-transformers` paketini etkileyebilir.

## Aşama 1: Sürüm yükseltme, minimum kod değişikliği (önerilen)

Ayrı branch'te yapılacak: `upgrade-ragas-0.4.4`

1. `requirements.txt` içinde `ragas==0.3.9` satırı `ragas==0.4.4` olacak, ardından kurulum.
   → kontrol: `pip check` temiz çıkmalı.
2. `_ragas_compat.py` dosyasından Vertex AI stub'ı kaldırılacak, asyncio düzeltmeleri kalacak.
   → kontrol: `import ragas` ve tüm backend modülleri hatasız yüklenmeli.
3. Deprecation uyarıları log'u kirletirse yalnızca ragas uyarıları susturulacak.
4. Testler:
   - Arayüz açılıyor mu (UI build).
   - İngilizce ve Almanca küçük değerlendirme (hakem: GPT-6 Luna), NaN çıkmamalı.
   - Almanca prompt uyarlaması çalışıyor mu.
   - Almanca testset üretimi (5 soru).
   - Reranker (`BAAI/bge-reranker-v2-m3`) yükleniyor mu.
   - Bir tam karşılaştırma çalıştırması ve PDF raporu.
5. Aynı veri ve aynı hakemle 0.3.9 ile 0.4.4 puanları yan yana karşılaştırılıp raporlanacak.

## Aşama 2 (isteğe bağlı): Yeni metrik API'sine geçiş

1. `evaluation.py` dosyasında `evaluate()` yerine `ragas.metrics.collections` metrikleri kullanılacak.
   - Her soru için `ascore()` çağrılacak.
   - Eşzamanlılık `EVALUATOR_MAX_WORKERS` (4) ile sınırlanacak.
   - Hata veren hücre NaN olacak ve log'a yazılacak; bugün bu hatalar sessizce kayboluyor.
   - LLM `llm_factory` ile kurulacak (OpenRouter `base_url`, `max_tokens=4096`), embedding de buna uygun kurulacak.
2. Almanca için her metriğin prompt'ları `prompt.adapt("german", llm)` ile çevrilecek; sonuç (dil, model) çiftine göre önbelleğe alınacak.
3. `evaluate_pipeline` aynı şeyi döndürmeye devam edecek, `(scores_dict, per_question_df)`. Orchestrator, UI ve PDF tarafına dokunulmayacak.
4. `testset_generation.py` eski wrapper'larla kalacak, çünkü 0.4.4'te başka bir yolu yok.
5. Aşama 1'deki tüm testler tekrarlanacak ve puan farkları raporlanacak.

## Riskler

- **Puan kayması.** Yeni metriklerin prompt'ları farklı. Eski raporlarla doğrudan karşılaştırma yapılmamalı.
- **`huggingface_hub` çakışması.** Güncelleme `sentence-transformers` ile çakışabilir. Sorun çıkarsa sürüm sabitlenecek.
- **Test maliyeti.** Küçük testler Luna ile birkaç sent tutar. Tam karşılaştırmanın maliyeti seçili model sayısına bağlı.
- **Geri dönüş.** `ragas==0.3.9` yeniden kurulur ve branch silinir.

## Öneri

Şimdilik yalnızca Aşama 1 yapılsın. Aşama 2, ragas eski API'yi kaldırdığında veya yeni bir metriğe ihtiyaç duyulduğunda ele alınsın.
