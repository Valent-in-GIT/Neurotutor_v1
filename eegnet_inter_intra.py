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
# EEGNet Model Implementation
# ------------------------------
def crear_eegnet(nb_classes, Chans=42, Samples=375, dropoutRate=0.5, 
                kernLength=64, F1=8, D=2, F2=16, norm_rate=0.25):
    """
    Crea el modelo EEGNet según el paper original:
    Lawhern et al. EEGNet: A Compact Convolutional Network for EEG-based 
    Brain-Computer Interfaces. Journal of Neural Engineering, 2018.
    
    Args:
        nb_classes     : int, número de clases a clasificar
        Chans          : int, número de canales EEG
        Samples        : int, número de muestras de tiempo en cada época
        dropoutRate    : float, tasa de dropout
        kernLength     : int, longitud del kernel en la primera capa
        F1             : int, número de filtros en la primera capa
        D              : int, número de filtros espaciales a aprender
        F2             : int, número de puntos en la capa densa
        norm_rate      : float, tasa para la restricción de norma máxima
    
    Returns:
        model          : modelo EEGNet compilado
    """
    input1 = Input(shape=(1, Chans, Samples))

    ##################################################################
    # Block 1
    block1 = Conv2D(F1, (1, kernLength), padding='same',
                   input_shape=(1, Chans, Samples),
                   use_bias=False, data_format='channels_first')(input1)
    block1 = BatchNormalization(axis=1)(block1)
    
    # DepthwiseConv2D
    block1 = DepthwiseConv2D((Chans, 1), depth_multiplier=D,
                            depthwise_constraint=max_norm(1.),
                            data_format='channels_first',
                            use_bias=False)(block1)
    block1 = BatchNormalization(axis=1)(block1)
    block1 = Activation('elu')(block1)
    block1 = AveragePooling2D((1, 4), data_format='channels_first')(block1)
    block1 = Dropout(dropoutRate)(block1)
    
    ##################################################################
    # Block 2
    block2 = SeparableConv2D(F2, (1, 16),
                           data_format='channels_first',
                           use_bias=False, padding='same')(block1)
    block2 = BatchNormalization(axis=1)(block2)
    block2 = Activation('elu')(block2)
    block2 = AveragePooling2D((1, 8), data_format='channels_first')(block2)
    block2 = Dropout(dropoutRate)(block2)
    
    ##################################################################
    # Clasificación
    flatten = Flatten(name='flatten')(block2)
    dense = Dense(nb_classes, name='dense', 
                 kernel_constraint=max_norm(norm_rate))(flatten)
    softmax = Activation('softmax', name='softmax')(dense)
    
    return Model(inputs=input1, outputs=softmax)

# ------------------------------
# FUNCIONES DE EVALUACIÓN MODIFICADAS
# ------------------------------
def evaluar_kfold_por_sujeto(X, y, sujeto_ids, n_splits=5):
    sujetos_unicos = np.unique(sujeto_ids)
    resultados_todos = []
    
    print("\nEvaluación K-Fold por sujeto:")
    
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
            
            model = crear_eegnet(nb_classes=y_train_cat.shape[1], Chans=X.shape[1], Samples=X.shape[2])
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
        
        model = crear_eegnet(nb_classes=2, Chans=X.shape[1], Samples=X.shape[2])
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
    guardar_resultados(resultados_kfold, "resultados_kfold_por_sujeto_eegnet.csv")
    
    # Segunda estrategia: Leave-One-Subject-Out
    print("\n" + "="*50)
    print("EVALUACIÓN LEAVE-ONE-SUBJECT-OUT")
    print("="*50)
    resultados_loso = evaluar_leave_one_subject_out(X, y, sujeto_ids)
    guardar_resultados(resultados_loso, "resultados_leave_one_subject_out_eegnet.csv")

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