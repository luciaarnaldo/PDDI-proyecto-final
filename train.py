"""
Pipeline de entrenamiento y evaluación para clasificación de nodos.

El modelo recibe el grafo completo (features y aristas de todos los nodos), pero la pérdida solo se 
calcula con las etiquetas de los nodos de entrenamiento y la accuracy se calcula sobre los nodos de 
validación y test.

Cada dataset tiene 10 repartos distintos de sus nodos entre train, validación y test (los splits de 
Geom-GCN). Entrenamos el modelo una vez con cada reparto, cada vez con una semilla distinta, 
y damos la accuracy en test como media ± desviación estándar de las 10 ejecuciones.

Ejemplo de uso:    python train.py --model gcn --dataset Cora

"""

    
# Librerías 
import argparse
import random
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torch_geometric.transforms as T
from torch_geometric.datasets import Planetoid, WebKB

# Modelos
from models.gcn import GCN
from models.gat import GAT



# Hiperparámetros

HIDDEN_DIM = 64          # neuronas de las capas ocultas
NUM_LAYERS = 2           # número de capas del modelo
DROPOUT = 0.5            # probabilidad de dropout
LR = 0.01                # learning rate de Adam
WEIGHT_DECAY = 5e-4      # regularización L2 sobre los pesos
MAX_EPOCHS = 500         # máximo de épocas por ejecución
PATIENCE = 100           # épocas sin mejorar en validación antes de parar
NUM_SPLITS = 10          # número de splits de Geom-GCN (una ejecución por split)


# Datasets disponibles

PLANETOID = ['Cora', 'CiteSeer']             # homofílicos (redes de citas)
WEBKB = ['Texas', 'Wisconsin', 'Cornell']    # heterofílicos (páginas web)


# Modelos disponibles

# Todos los modelos deben crearse como Modelo(in_dim, hidden_dim, out_dim, num_layers, dropout)
# y su forward debe ser forward(x, edge_index).
MODELS = {
    'gcn': GCN,
    'gat': GAT
}


# Reproducibilidad

def set_seed(seed):
    """
    Fijamos la semilla de todos los generadores aleatorios que intervienen
    (Python, NumPy y PyTorch), para que la inicialización de los pesos y el
    dropout sean iguales en cada ejecución.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # por si se ejecuta en GPU (por ejemplo en Colab)


# Datos

def load_dataset(name):
    """
    Cargamos el dataset indicado con los 10 splits de Geom-GCN. PyG lo descarga 
    y lo guardamos en la carpeta data.

    - Cora y CiteSeer: Grafos no dirigidos.
    - Texas, Wisconsin y Cornell: Sus grafos son dirigidos, así que los
      convertimos a no dirigidos para tratarlos igual que Cora y CiteSeer.

    """
    if name in PLANETOID:
        return Planetoid(root='data', name=name, split='geom-gcn')
    elif name in WEBKB:
        return WebKB(root='data', name=name, transform=T.ToUndirected())
    else:
        raise ValueError(f'Dataset desconocido: {name}. Disponibles: {PLANETOID + WEBKB}')


def get_masks(data, split_idx):
    """
    Devolvemos las máscaras de train, validación y test del split indicado.
    Las máscaras son matrices [N, 10] (una columna por split) y nos quedamos con la columna split_idx.
    """
    return (data.train_mask[:, split_idx],
            data.val_mask[:, split_idx],
            data.test_mask[:, split_idx])


# Modelos

def build_model(name, in_dim, out_dim):
    """Creamos el modelo indicado a partir del registro MODELS."""
    if name not in MODELS:
        raise ValueError(f'Modelo desconocido: {name}. Disponibles: {list(MODELS)}')

    model_class = MODELS[name]
    return model_class(
        in_dim=in_dim,
        hidden_dim=HIDDEN_DIM,
        out_dim=out_dim,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
    )


# Entrenamiento y evaluación

def train(model, optimizer, data, train_mask):
    """Realiza una época de entrenamiento y devuelve la pérdida."""
    model.train()                  # activa el dropout
    optimizer.zero_grad()          # reinicia los gradientes de la época anterior

    # Forward sobre el grafo completo: predicción para todos los nodos
    out = model(data.x, data.edge_index)

    # Entropía cruzada calculada solo sobre los nodos de entrenamiento
    loss = F.cross_entropy(out[train_mask], data.y[train_mask])

    loss.backward()                # retropropagación
    optimizer.step()               # actualización de los pesos
    return loss.item()


@torch.no_grad()                   # no se calculan gradientes al evaluar
def evaluate(model, data, mask):
    """Devuelve la accuracy sobre los nodos indicados por mask (train, val o test)."""
    model.eval()                   # desactiva el dropout
    out = model(data.x, data.edge_index)
    pred = out.argmax(dim=1)       # clase con mayor puntuación
    correct = (pred[mask] == data.y[mask])
    return correct.float().mean().item()


def run(model_name, dataset, seed, split_idx):
    """
    Entrenamos un modelo desde cero sobre el split split_idx del dataset con la semilla indicada,
    usando early stopping sobre validación.

    Devuelve un diccionario con la mejor accuracy en validación, la accuracy en test
    en esa época, la época en la que se alcanzó y el tiempo medio por época.
    """
    data = dataset[0]  # el dataset contiene un único grafo
    train_mask, val_mask, test_mask = get_masks(data, split_idx)

    # Fijamos la semilla para reproducibilidad
    set_seed(seed)

    model = build_model(model_name, in_dim=dataset.num_features, out_dim=dataset.num_classes)

    # Adam con weight decay (regularización L2 sobre los pesos)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    # Early stopping: en cada época evaluamos en validación y nos quedamos con la accuracy de test
    # de la época con mejor accuracy en validación. Si la validación no mejora durante PATIENCE 
    # épocas seguidas, paramos.
    best_val_acc = 0.0
    test_acc_at_best = 0.0
    best_epoch = 0
    epochs_without_improvement = 0

    start_time = time.perf_counter()  # empezamos a medir el tiempo de entrenamiento

    for epoch in range(1, MAX_EPOCHS + 1):
        train(model, optimizer, data, train_mask)
        val_acc = evaluate(model, data, val_mask)

        if val_acc > best_val_acc:
            # Nueva mejor época: guardamos su accuracy en test
            best_val_acc = val_acc
            test_acc_at_best = evaluate(model, data, test_mask)
            best_epoch = epoch
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:
            break

    # Tiempo medio por época (incluye la evaluación en validación de cada época)
    time_per_epoch = (time.perf_counter() - start_time) / epoch

    return {
        'best_epoch': best_epoch,
        'val_acc': best_val_acc,
        'test_acc': test_acc_at_best,
        'time_per_epoch': time_per_epoch,
    }


# Programa principal

# Este bloque solo se ejecuta al lanzar `python train.py`

if __name__ == '__main__':
    # Leemos el modelo y el dataset desde la terminal
    parser = argparse.ArgumentParser(description='Entrena un modelo de clasificación de nodos.')
    parser.add_argument('--model', required=True, help=f'modelo a entrenar: {list(MODELS)}')
    parser.add_argument('--dataset', required=True, help=f'dataset: {PLANETOID + WEBKB}')
    args = parser.parse_args()

    dataset = load_dataset(args.dataset)
    results_file = f'results/{args.model}_{args.dataset.lower()}.csv'

    rows = []  # una fila por ejecución

    # Una ejecución por split: el split i con la semilla i
    for split_idx in range(NUM_SPLITS):
        seed = split_idx
        result = run(args.model, dataset, seed, split_idx)

        # Añadimos a los resultados la información que identifica la ejecución
        row = {
            'model': args.model,
            'dataset': args.dataset,
            'split_idx': split_idx,
            'seed': seed,
            'num_layers': NUM_LAYERS,
            **result,  # best_epoch, val_acc, test_acc y time_per_epoch
        }
        rows.append(row)

        print(f"Split {split_idx} | mejor época {row['best_epoch']:3d} | "
              f"val {row['val_acc']:.4f} | test {row['test_acc']:.4f}")

    # Guardamos todos los resultados en un CSV
    df = pd.DataFrame(rows)
    df.to_csv(results_file, index=False, float_format='%.4f')

    print()
    print(f"{args.model} en {args.dataset} ({NUM_SPLITS} splits): "
          f"{df['test_acc'].mean():.4f} ± {df['test_acc'].std(ddof=0):.4f}")
    print(f'Resultados guardados en {results_file}')