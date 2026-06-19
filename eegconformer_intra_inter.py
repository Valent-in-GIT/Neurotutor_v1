import numpy as np
import pandas as pd
from scipy.io import loadmat
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split, KFold, GroupKFold
from tensorflow.keras.models import load_model, Model
from tensorflow.keras.layers import (Input, Dense, Conv2D, AveragePooling2D,
                                     DepthwiseConv2D, SeparableConv2D, BatchNormalization,
                                     Activation, Dropout, Flatten, Reshape, LayerNormalization,
                                     MultiHeadAttention, Add, GlobalAveragePooling1D)
from tensorflow.keras.constraints import max_norm
from tensorflow.keras.regularizers import l2
from tensorflow.keras.activations import gelu
from tensorflow import transpose, expand_dims, matmul
from tensorflow.keras import backend as K
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score)
import seaborn as sns
import matplotlib.pyplot as plt
import os
from joblib import dump, load
import tensorflow as tf


# ------------------------------
# CARGA Y PREPARACIÓN DE DATOS
# ------------------------------
def cargar_datos_mat(ruta_archivo):
    mat_data = loadmat(ruta_archivo, squeeze_me=True, struct_as_record=False)
    datos_mat = mat_data['datos_chann_select_1020']
    datos = {}

    for tarea in ['task1', 'task2']:
        sujetos = getattr(datos_mat, tarea)
        if not isinstance(sujetos, (list, np.ndarray)):
            sujetos = [sujetos]
        datos[tarea] = sujetos

    return datos

def preparar_datos_con_etiquetas(datos_tarea, etiqueta_tarea):
    X_total, y_total, sujeto_ids = [], [], []

    for sujeto_idx, sujeto in enumerate(datos_tarea):
        if sujeto.ndim != 3:
            continue
        n_epocas = sujeto.shape[2]
        for epoca_idx in range(n_epocas):
            X_total.append(sujeto[:, :, epoca_idx])
            y_total.append(etiqueta_tarea)
            sujeto_ids.append(sujeto_idx)

    X_total = np.stack(X_total, axis=0)
    y_total = np.array(y_total)
    sujeto_ids = np.array(sujeto_ids)
    return X_total, y_total, sujeto_ids

def ajustar_formato_eegnet(X):
    return X[:, np.newaxis, :, :]

# ------------------------------
# EEG Conformer Model 
# ------------------------------
class TokenAndPositionEmbedding(tf.keras.layers.Layer):
    def __init__(self, maxlen, vocab_size, embed_dim):
        super().__init__()
        self.token_emb = tf.keras.layers.Embedding(input_dim=vocab_size, output_dim=embed_dim)
        self.pos_emb = tf.keras.layers.Embedding(input_dim=maxlen, output_dim=embed_dim)

    def call(self, x):
        maxlen = tf.shape(x)[-2]
        positions = tf.range(start=0, limit=maxlen, delta=1)
        positions = self.pos_emb(positions)
        x = self.token_emb(x)
        return x + positions

class TransformerBlock(tf.keras.layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, dropout_rate=0.1):
        super().__init__()
        self.att = MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)
        self.ffn = tf.keras.Sequential([
            Dense(ff_dim, activation="gelu"),
            Dense(embed_dim),
        ])
        self.layernorm1 = LayerNormalization(epsilon=1e-6)
        self.layernorm2 = LayerNormalization(epsilon=1e-6)
        self.dropout1 = Dropout(dropout_rate)
        self.dropout2 = Dropout(dropout_rate)
    
    def call(self, inputs, training=False):
        attn_output = self.att(inputs, inputs)
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(inputs + attn_output)
        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output, training=training)
        return self.layernorm2(out1 + ffn_output)

def crear_eegconformer(nb_classes, Chans=42, Samples=375, dropoutRate=0.5, 
                      num_heads=4, ff_dim=None, num_transformer_blocks=2,
                      temporal_kernel=32, temporal_pool=4, spatial_kernel=None,
                      filters=16):
    """
    Crea un modelo EEG Conformer con dimensiones adaptativas
    """
    if spatial_kernel is None:
        spatial_kernel = Chans
    
    if ff_dim is None:
        ff_dim = filters * 4
    
    input_layer = Input(shape=(1, Chans, Samples))
    
    x = Conv2D(filters=filters, 
               kernel_size=(1, temporal_kernel), 
               padding='valid',
               data_format='channels_first')(input_layer)
    x = BatchNormalization(axis=1)(x)
    x = Activation('elu')(x)
    
    temporal_after_conv = Samples - (temporal_kernel - 1)
    
    if temporal_pool > 1:
        x = AveragePooling2D(pool_size=(1, temporal_pool), 
                            data_format='channels_first')(x)
        temporal_after_pool = temporal_after_conv // temporal_pool
    else:
        temporal_after_pool = temporal_after_conv
    
    x = Dropout(dropoutRate)(x)
    
    x = Conv2D(filters=filters, 
               kernel_size=(spatial_kernel, 1), 
               padding='valid',
               data_format='channels_first')(x)
    x = BatchNormalization(axis=1)(x)
    x = Activation('elu')(x)
    x = Dropout(dropoutRate)(x)
    
    spatial_after_conv = Chans - (spatial_kernel - 1)
    
    seq_length = temporal_after_pool
    embed_dim = filters * spatial_after_conv
    
    x = Reshape((seq_length, embed_dim))(x)
    
    for _ in range(num_transformer_blocks):
        x = TransformerBlock(embed_dim=embed_dim, 
                           num_heads=num_heads, 
                           ff_dim=ff_dim,
                           dropout_rate=dropoutRate)(x)
    
    x = GlobalAveragePooling1D()(x)
    x = Dropout(dropoutRate)(x)
    output_layer = Dense(nb_classes, activation='softmax')(x)
    
    return Model(inputs=input_layer, outputs=output_layer)

# ------------------------------
# FUNCIONES DE EVALUACIÓN MODIFICADAS
# ------------------------------
def evaluar_kfold_por_sujeto(X, y, sujeto_ids, n_splits=5):
    sujetos_unicos = np.unique(sujeto_ids)
    resultados_todos = []
    
    print("\n🔍 Evaluación K-Fold por sujeto:")
    
    for sujeto_id in sujetos_unicos:
        print(f"\n=== Evaluando sujeto {sujeto_id} ===")
        
        # Filtrar datos del sujeto actual
        mask = sujeto_ids == sujeto_id
        X_suj = X[mask]
        y_suj = y[mask]
        
        if len(np.unique(y_suj)) < 2:
            print(f"Sujeto {sujeto_id} tiene solo una clase. Saltando...")
            continue
        
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
        fold_results = []
        
        for fold, (train_idx, test_idx) in enumerate(kf.split(X_suj)):
            print(f"\nFold {fold + 1}/{n_splits}")
            
            X_train, X_test = X_suj[train_idx], X_suj[test_idx]
            y_train, y_test = y_suj[train_idx], y_suj[test_idx]
            
            X_train_eegnet = ajustar_formato_eegnet(X_train)
            X_test_eegnet = ajustar_formato_eegnet(X_test)
            y_train_cat = to_categorical(y_train)
            y_test_cat = to_categorical(y_test)
            
            model = crear_eegconformer(nb_classes=2, Chans=X.shape[1], Samples=X.shape[2])
            model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
            
            model.fit(X_train_eegnet, y_train_cat,
                     epochs=15,
                     batch_size=16,
                     verbose=0)
            
            y_pred_probs = model.predict(X_test_eegnet)
            y_pred = np.argmax(y_pred_probs, axis=1)
            y_true = np.argmax(y_test_cat, axis=1)
            
            fold_results.append({
                'sujeto_id': sujeto_id,
                'fold': fold,
                'accuracy': accuracy_score(y_true, y_pred),
                'precision': precision_score(y_true, y_pred),
                'recall': recall_score(y_true, y_pred),
                'f1': f1_score(y_true, y_pred),
                'roc_auc': roc_auc_score(y_true, y_pred_probs[:, 1]),
                'n_muestras': len(y_true)
            })
        
        # Calcular promedios por sujeto
        df_fold = pd.DataFrame(fold_results)
        resultados_todos.extend(fold_results)
        
        print(f"\nResultados promedio para sujeto {sujeto_id}:")
        print(df_fold.mean(numeric_only=True))
    
    return resultados_todos

def evaluar_leave_one_subject_out(X, y, sujeto_ids):
    sujetos_unicos = np.unique(sujeto_ids)
    resultados = []
    
    print("\nEvaluación Leave-One-Subject-Out:")
    
    for test_sujeto in sujetos_unicos:
        print(f"\n=== Evaluando con sujeto {test_sujeto} como test ===")
        
        # Dividir datos
        train_mask = sujeto_ids != test_sujeto
        test_mask = sujeto_ids == test_sujeto
        
        X_train, X_test = X[train_mask], X[test_mask]
        y_train, y_test = y[train_mask], y[test_mask]
        
        if len(np.unique(y_train)) < 2 or len(np.unique(y_test)) < 2:
            print(f"Sujeto {test_sujeto} tiene solo una clase en train/test. Saltando...")
            continue
        
        X_train_eegnet = ajustar_formato_eegnet(X_train)
        X_test_eegnet = ajustar_formato_eegnet(X_test)
        y_train_cat = to_categorical(y_train)
        y_test_cat = to_categorical(y_test)
        
        model = crear_eegconformer(nb_classes=2, Chans=X.shape[1], Samples=X.shape[2])
        model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
        
        model.fit(X_train_eegnet, y_train_cat,
                 epochs=15,
                 batch_size=16,
                 verbose=0)
        
        y_pred_probs = model.predict(X_test_eegnet)
        y_pred = np.argmax(y_pred_probs, axis=1)
        y_true = np.argmax(y_test_cat, axis=1)
        
        resultados.append({
            'test_sujeto': test_sujeto,
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred),
            'recall': recall_score(y_true, y_pred),
            'f1': f1_score(y_true, y_pred),
            'roc_auc': roc_auc_score(y_true, y_pred_probs[:, 1]),
            'n_muestras_train': len(y_train),
            'n_muestras_test': len(y_test)
        })
        
        print(f"Resultados para sujeto {test_sujeto} como test:")
        print(f"Accuracy: {resultados[-1]['accuracy']:.3f}, F1: {resultados[-1]['f1']:.3f}")
    
    return resultados

# ------------------------------
# FLUJO PRINCIPAL MODIFICADO
# ------------------------------
def main():
    ruta_mat = 'datos_channel_select1020.mat'
    datos = cargar_datos_mat(ruta_mat)

    X_t1, y_t1, s_ids_t1 = preparar_datos_con_etiquetas(datos['task1'], 0)
    X_t2, y_t2, s_ids_t2 = preparar_datos_con_etiquetas(datos['task2'], 1)

    X = np.concatenate([X_t1, X_t2], axis=0)
    y = np.concatenate([y_t1, y_t2], axis=0)
    sujeto_ids = np.concatenate([s_ids_t1, s_ids_t2], axis=0)

    # Primera estrategia: K-Fold por sujeto
    print("\n" + "="*50)
    print("EVALUACIÓN K-FOLD POR SUJETO")
    print("="*50)
    resultados_kfold = evaluar_kfold_por_sujeto(X, y, sujeto_ids, n_splits=5)
    guardar_resultados(resultados_kfold, "resultados_kfold_por_sujeto_eegconformerv1.csv")
    
    # Segunda estrategia: Leave-One-Subject-Out
    print("\n" + "="*50)
    print("EVALUACIÓN LEAVE-ONE-SUBJECT-OUT")
    print("="*50)
    resultados_loso = evaluar_leave_one_subject_out(X, y, sujeto_ids)
    guardar_resultados(resultados_loso, "resultados_leave_one_subject_out_eegconformerv1.csv")

def guardar_resultados(resultados, nombre_archivo):
    df = pd.DataFrame(resultados)
    df.to_csv(nombre_archivo, index=False)
    print(f"\nResultados guardados en {nombre_archivo}")
    
    # Imprimir resumen estadístico
    if 'accuracy' in df.columns:
        print("\nResumen estadístico:")
        print(df.describe())

if __name__ == "__main__":
    main()