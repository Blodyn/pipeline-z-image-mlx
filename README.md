# Z-Image — Pipeline Python pour la génération d'images

Pipeline Python pour la génération d'images avec les modèles **Z-Image** et **Z-Image-Turbo** de Tongyi-MAI, optimisé pour Apple Silicon grâce au framework [MLX](https://github.com/ml-explore/mlx).

Ce projet expose une API programmatique simple via `orchestrator.py`, permettant d'utiliser le modèle directement depuis votre propre code Python, sans passer par une interface en ligne de commande.

---

## Sommaire

- [Fonctionnalités](#fonctionnalités)
- [Prérequis](#prérequis)
- [Installation](#installation)
- [Démarrage rapide](#démarrage-rapide)
- [Fonctionnement du pipeline](#fonctionnement-du-pipeline)
- [Utilisation](#utilisation)
  - [Génération texte → image (txt2img)](#génération-texte--image-txt2img)
  - [Génération image → image (img2img)](#génération-image--image-img2img)
  - [Charger le modèle une seule fois](#charger-le-modèle-une-seule-fois)
  - [Quantification du modèle](#quantification-du-modèle)
  - [Utilisation de LoRA](#utilisation-de-lora)
  - [Sauvegarde d'un modèle quantifié](#sauvegarde-dun-modèle-quantifié)
- [Référence de l'API](#référence-de-lapi)
- [Modèles disponibles](#modèles-disponibles)
- [Architecture du projet](#architecture-du-projet)

---

## Fonctionnalités

- **Génération texte → image** (txt2img) à partir d'un simple prompt textuel
- **Génération image → image** (img2img) à partir d'une image de référence
- **Deux modèles** : `z-image` (qualité) et `z-image-turbo` (rapide, ~9 étapes)
- **Quantification** des poids (3, 4, 5, 6 ou 8 bits) pour réduire l'empreinte mémoire
- **Support des LoRA** pour appliquer des adaptateurs fins au modèle
- **Schedulers configurables** (`flow_match_euler_discrete`, `linear`, etc.)
- **Reproductibilité** par seed
- **Export des métadonnées** de génération en JSON (sidecar)
- **Optimisation MLX** native pour les puces Apple Silicon (M1/M2/M3/M4)

---

## Prérequis

- **macOS** avec une puce **Apple Silicon** (M1, M2, M3 ou M4) — MLX est requis
- **Python 3.10** ou supérieur
- Une connexion internet pour télécharger les poids depuis Hugging Face lors du premier chargement

---

## Installation

Placez-vous à la racine du projet et installez les dépendances Python nécessaires :

```bash
pip install mlx pillow huggingface_hub transformers numpy tqdm
```

> Selon votre environnement, certaines dépendances secondaires peuvent être requises (par exemple `safetensors`). Installez-les au besoin si Python signale un import manquant.

---

## Démarrage rapide

Le strict minimum pour générer une image :

```python
from orchestrator import run_generate

image = run_generate(
    prompt="Un paysage de montagne au coucher du soleil, style cinématographique",
    seed=42,
    output_path="sortie.png",
)
```

Lors du premier appel, les poids du modèle (par défaut `z-image-turbo`) seront automatiquement téléchargés depuis Hugging Face puis mis en cache localement. Les appels suivants seront plus rapides.

---

## Fonctionnement du pipeline

Le pipeline suit l'architecture classique d'un modèle de diffusion latent, en trois grandes étapes :

1. **Encodage du prompt** — Le texte est tokenisé puis transformé en embeddings via un **text encoder**.
2. **Boucle de diffusion** — À partir d'un bruit latent initial, le **transformer** prédit itérativement le bruit à retirer pour faire émerger l'image. Le nombre d'étapes (`steps`) contrôle la qualité au prix du temps de calcul (≈ 9 pour Turbo, ≈ 50 pour la version standard).
3. **Décodage** — Les latents finaux sont décodés en image RGB par le **VAE** (Variational AutoEncoder).

Le module `orchestrator.py` enveloppe ces étapes derrière des fonctions `run_*` faciles à appeler. En interne, c'est la classe `ZImage` (dans `z_image/variants/z_image.py`) qui orchestre les composants : tokenizer, text encoder, transformer, VAE, scheduler, gestion des LoRA, callbacks et quantification.

Schématiquement :

```
prompt ──► tokenizer ──► text_encoder ──► embeddings
                                              │
seed ──► bruit latent ──┐                     ▼
                        ├──► transformer (×N steps) ──► latents débruités
scheduler ──────────────┘                                       │
                                                                ▼
                                                              VAE ──► image
```

---

## Utilisation

### Génération texte → image (txt2img)

```python
from orchestrator import run_generate

image = run_generate(
    prompt="A futuristic cityscape at sunset, neon lights, cinematic",
    seed=42,
    steps=9,
    width=1024,
    height=1024,
    model="z-image-turbo",
    output_path="output.png",
)
```

L'objet retourné expose :

- `.image` — l'objet `PIL.Image.Image` sous-jacent
- `.save(path=..., export_json_metadata=True)` — sauvegarde manuelle avec métadonnées optionnelles

### Génération image → image (img2img)

Passez simplement `image_path` et `image_strength` :

```python
from orchestrator import run_generate

image = run_generate(
    prompt="Le même paysage, mais en hiver, sous la neige",
    image_path="paysage_initial.png",
    image_strength=0.6,   # 0.0 = aucun changement, 1.0 = redessine entièrement
    seed=123,
    output_path="output_hiver.png",
)
```

### Charger le modèle une seule fois

Le chargement du modèle prend du temps. Si vous prévoyez plusieurs générations, chargez-le une fois et réutilisez-le :

```python
from orchestrator import run_load_model, run_generate

modele = run_load_model(model="z-image-turbo")

img1 = run_generate(prompt="Un chat astronaute", seed=1, model_instance=modele, output_path="chat.png")
img2 = run_generate(prompt="Un chien explorateur", seed=2, model_instance=modele, output_path="chien.png")
img3 = run_generate(prompt="Un renard pirate",     seed=3, model_instance=modele, output_path="renard.png")
```

### Quantification du modèle

Pour réduire la mémoire utilisée (utile sur les machines avec moins de RAM unifiée), passez le paramètre `quantize` :

```python
modele = run_load_model(model="z-image-turbo", quantize=8)   # 8 bits
# valeurs acceptées : 3, 4, 5, 6, 8
```

### Utilisation de LoRA

Vous pouvez appliquer un ou plusieurs adaptateurs LoRA :

```python
modele = run_load_model(
    model="z-image-turbo",
    lora_paths=["chemin/vers/mon_lora.safetensors"],
    lora_scales=[0.8],
)

image = run_generate(
    prompt="Portrait dans le style de mon LoRA",
    seed=7,
    model_instance=modele,
    output_path="portrait.png",
)
```

### Sauvegarde d'un modèle quantifié

Pour conserver localement une version quantifiée du modèle (et éviter de re-quantifier à chaque démarrage) :

```python
from orchestrator import run_save_model

run_save_model(
    base_path="./mon_modele_quantifie_8bits",
    model="z-image-turbo",
    quantize=8,
)
```

Vous pourrez ensuite le recharger :

```python
modele = run_load_model(model_path="./mon_modele_quantifie_8bits")
```

---

## Référence de l'API

Toutes les fonctions publiques sont exposées dans `orchestrator.py`.

### `run_generate(prompt, ...) → GeneratedImage`

Génère une image. Principaux paramètres :

| Paramètre | Type | Défaut | Description |
|---|---|---|---|
| `prompt` | `str` | — | Description textuelle de l'image à générer |
| `seed` | `int` | `0` | Seed pour la reproductibilité |
| `steps` | `int \| None` | auto | Nombre d'étapes de débruitage (9 pour Turbo, 50 pour standard) |
| `width`, `height` | `int` | `1024` | Dimensions en pixels (arrondies au multiple de 16 inférieur) |
| `guidance` | `float \| None` | `None` | Échelle de classifier-free guidance (sans effet sur Turbo) |
| `negative_prompt` | `str \| None` | `None` | Prompt négatif (utile uniquement si `guidance > 1.0`) |
| `image_path` | `str \| Path \| None` | `None` | Image de référence pour img2img |
| `image_strength` | `float \| None` | `None` | Force du débruitage en img2img (0.0 → 1.0) |
| `scheduler` | `str \| None` | auto | Scheduler à utiliser |
| `model` | `str \| ModelConfig \| None` | `"z-image-turbo"` | Modèle à charger (ignoré si `model_instance` est fourni) |
| `quantize` | `int \| None` | `None` | Bits de quantification (3, 4, 5, 6 ou 8) |
| `model_path` | `str \| None` | `None` | Dossier local ou repo HF alternatif |
| `lora_paths` | `list[str] \| None` | `None` | Liste des chemins de fichiers LoRA |
| `lora_scales` | `list[float] \| None` | `None` | Liste des poids LoRA correspondants |
| `model_instance` | `ZImage \| None` | `None` | Instance déjà chargée à réutiliser |
| `output_path` | `str \| Path \| None` | `None` | Chemin de sauvegarde (supporte le placeholder `{seed}`) |
| `export_metadata` | `bool` | `False` | Si `True`, écrit un fichier `.metadata.json` à côté de l'image |

### `run_load_model(...) → ZImage`

Charge un modèle Z-Image et renvoie l'instance prête à l'emploi.

### `run_save_model(base_path, ...)`

Sauvegarde le modèle (éventuellement quantifié) dans un dossier local.

### `run_list_models() → list[str]`

Renvoie la liste des identifiants de modèles disponibles.

### `run_get_model_config(model="z-image-turbo") → ModelConfig`

Renvoie l'objet `ModelConfig` correspondant à un identifiant donné.

---

## Modèles disponibles

| Identifiant | Repo Hugging Face | Étapes recommandées | Guidance |
|---|---|---|---|
| `z-image` | `Tongyi-MAI/Z-Image` | 50 | Oui |
| `z-image-turbo` | `Tongyi-MAI/Z-Image-Turbo` | 9 | Non (forcée à 0) |

Les alias `zimage` et `zimage-turbo` sont également acceptés.

---

## Architecture du projet

```
.
├── orchestrator.py                  # Point d'entrée programmatique (API run_*)
└── z_image/
    ├── __init__.py                  # Expose ZImage, ZImageTurbo, ZImageInitializer
    ├── z_image_initializer.py       # Initialisation des composants (poids, LoRA, tokenizer)
    ├── variants/                    # Classe ZImage principale (boucle de diffusion)
    ├── model/
    │   ├── z_image_transformer/     # Transformer de diffusion (DiT)
    │   ├── z_image_text_encoder/    # Encodeur de prompt
    │   └── z_image_vae/             # VAE (encoder + decoder)
    ├── common/
    │   ├── config/                  # Configuration des modèles
    │   ├── schedulers/              # Schedulers (Flow Match Euler, Linear, etc.)
    │   ├── lora/                    # Chargement et application des LoRA
    │   ├── vae/                     # Utilitaires VAE (tiling, etc.)
    │   └── ...
    ├── latent_creator/              # Création des latents initiaux
    ├── callbacks/                   # Système de callbacks pour le suivi
    ├── utils/                       # Utilitaires (image, dimensions, exceptions, etc.)
    ├── weights/                     # Définitions des poids et mapping LoRA
    └── variants/                    # Variantes de modèles
```

---

## Astuces

- **Premier lancement long ?** C'est normal : les poids (~plusieurs Go) sont téléchargés depuis Hugging Face et mis en cache.
- **Erreur de mémoire ?** Essayez `quantize=8` ou `quantize=4` pour alléger le modèle.
- **Reproductibilité** : à seed et paramètres identiques, deux exécutions donnent la même image.
- **Dimensions** : `width` et `height` sont automatiquement arrondies au multiple de 16 inférieur.
- **Interruption clavier** (`Ctrl+C`) pendant la génération : une `RuntimeError` est levée proprement, vous pouvez la capturer.
