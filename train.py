"""
Pipeline de entrenamiento y evaluación para clasificación de nodos.

El modelo recibe el grafo completo (features y aristas de todos los nodos), pero la pérdida solo se 
calcula con las etiquetas de los nodos de entrenamiento y la accuracy se calcula sobre los nodos de 
validación y test.

Para obtener un resultado fiable, entrenamos el modelo varias veces con semillas distintas y 
reportamos la accuracy en test como media ± desviación estándar.

Ejemplo de uso:    python train.py --model gcn --dataset Cora

"""

import argparse
import random
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid

from models.gcn import GCN



# Hiperparámetros

HIDDEN_DIM = 64          # neuronas de las capas ocultas
NUM_LAYERS = 2           # número de capas del modelo
DROPOUT = 0.5            # probabilidad de dropout
LR = 0.01                # learning rate de Adam
WEIGHT_DECAY = 5e-4      # regularización L2 sobre los pesos
MAX_EPOCHS = 500         # máximo de épocas por ejecución
PATIENCE = 100           # épocas sin mejorar en validación antes de parar
SEEDS = list(range(10))  # 10 ejecuciones con semillas 0, 1, ..., 9


# Modelos disponibles

# Todos los modelos deben crearse como Modelo(in_dim, hidden_dim, out_dim, num_layers, dropout)
# y su forward debe ser forward(x, edge_index).
MODELS = {
    'gcn': GCN,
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
    Cargamos el dataset indicado. PyG lo descarga y lo guardamos en la carpeta data.
    
    """
    if name in ['Cora', 'CiteSeer']:
        return Planetoid(root='data', name=name)
    else:
        raise ValueError(f'Dataset desconocido: {name}')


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

def train(model, optimizer, data):
    """Realiza una época de entrenamiento y devuelve la pérdida."""
    model.train()                  # activa el dropout
    optimizer.zero_grad()          # reinicia los gradientes de la época anterior

    # Forward sobre el grafo completo: predicción para todos los nodos
    out = model(data.x, data.edge_index)

    # Entropía cruzada calculada solo sobre los nodos de entrenamiento
    loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])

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


def run(model_name, dataset, seed):
    """
    Entrenamos un modelo desde cero sobre el dataset indicado con la semilla indicada,
    usando early stopping sobre validación.

    Devuelve un diccionario con la mejor accuracy en validación, la accuracy en test
    en esa época, la época en la que se alcanzó y el tiempo medio por época.
    """
    data = dataset[0]  # el dataset contiene un único grafo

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
        train(model, optimizer, data)
        val_acc = evaluate(model, data, data.val_mask)

        if val_acc > best_val_acc:
            # Nueva mejor época: guardamos su accuracy en test
            best_val_acc = val_acc
            test_acc_at_best = evaluate(model, data, data.test_mask)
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
    parser.add_argument('--dataset', required=True, help='dataset: Cora o CiteSeer')
    args = parser.parse_args()

    dataset = load_dataset(args.dataset)
    results_file = f'results/{args.model}_{args.dataset.lower()}.csv'

    rows = []  # una fila por ejecución

    for seed in SEEDS:
        result = run(args.model, dataset, seed)

        # Añadimos a los resultados la información que identifica la ejecución
        row = {
            'model': args.model,
            'dataset': args.dataset,
            'split': 'public',
            'seed': seed,
            'num_layers': NUM_LAYERS,
            **result,  # best_epoch, val_acc, test_acc y time_per_epoch
        }
        rows.append(row)

        print(f"Semilla {seed} | mejor época {row['best_epoch']:3d} | "
              f"val {row['val_acc']:.4f} | test {row['test_acc']:.4f}")

    # Guardamos todos los resultados en un CSV
    df = pd.DataFrame(rows)
    df.to_csv(results_file, index=False, float_format='%.4f')

    print()
    print(f"{args.model} en {args.dataset} ({len(SEEDS)} ejecuciones): "
          f"{df['test_acc'].mean():.4f} ± {df['test_acc'].std(ddof=0):.4f}")
    print(f'Resultados guardados en {results_file}')