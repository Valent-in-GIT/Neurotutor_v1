import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, lfilter
from sklearn.decomposition import PCA
from mne.decoding import CSP
from sklearn.model_selection import StratifiedKFold, LeaveOneGroupOut, train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
import pandas as pd
import os
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

def load_mat_data(file_path):
    mat_data = loadmat(file_path, squeeze_me=True, struct_as_record=False)
    datos_mat = mat_data['datos_chann_select_1020']
    
    datos = {}
    for task in ['task1', 'task2']:
        subjects = getattr(datos_mat, task)
        if not isinstance(subjects, (list, np.ndarray)):
            subjects = [subjects]
        datos[task] = subjects
    
    return datos

def prepare_data(data_task, label):
    X, y, subject_ids = [], [], []
    
    for subject_idx, subject in enumerate(data_task):
        if subject.ndim != 3:
            continue
            
        if subject.shape[0] < subject.shape[1]:
            subject = np.transpose(subject, (1, 0, 2))
            
        n_epochs = subject.shape[2]
        for epoch_idx in range(n_epochs):
            X.append(subject[:, :, epoch_idx])
            y.append(label)
            subject_ids.append(subject_idx)
    
    return np.stack(X), np.array(y), np.array(subject_ids)

def plot_feature_space(X, y, title, save_path=None, pca=False):
    plt.figure(figsize=(10, 8))
    
    if X.shape[1] >= 3:  # Si tenemos 3 o más componentes
        from mpl_toolkits.mplot3d import Axes3D
        ax = plt.subplot(111, projection='3d')
        scatter = ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=y, cmap=ListedColormap(['red', 'blue']), alpha=0.6)
        ax.set_xlabel('Componente 1')
        ax.set_ylabel('Componente 2')
        ax.set_zlabel('Componente 3')
    else:  # Para 2 componentes
        plt.scatter(X[:, 0], X[:, 1], c=y, cmap=ListedColormap(['red', 'blue']), alpha=0.6)
        plt.xlabel('Componente 1')
        plt.ylabel('Componente 2')
    
    plt.title(title)
    plt.colorbar(scatter, label='Clase')
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path)
        plt.close()
    else:
        plt.show()

def extract_csp_per_window(X, y, n_windows=6, n_csp_components=4, apply_pca=True, n_pca_components=3, save_plots=True):
    n_channels, n_samples, n_trials = X.shape
    window_len = n_samples // n_windows
    features_by_window = [[] for _ in range(n_windows)]
    
    # Directorio para guardar gráficos
    plot_dir = 'feature_space_plots'
    os.makedirs(plot_dir, exist_ok=True)
    
    for win in range(n_windows):
        start = win * window_len
        end = (win + 1) * window_len
        X_win = X[:, start:end, :]
        X_win = np.transpose(X_win, (2, 0, 1))  # (n_trials, n_channels, samples)
        
        # Aplicar CSP
        csp = CSP(n_components=n_csp_components, log=True, norm_trace=False)
        X_csp = csp.fit_transform(X_win, y)
        
        # Visualizar espacio CSP antes de PCA
        if save_plots and win == 0:  # Solo para la primera ventana para no saturar
            plot_feature_space(
                X_csp, y, 
                title=f'Espacio de características CSP (Ventana {win+1})\nAntes de PCA',
                save_path=f'{plot_dir}/csp_win{win+1}_before_pca.png'
            )
        
        if apply_pca:
            pca = PCA(n_components=n_pca_components)
            X_csp = pca.fit_transform(X_csp)
            
            # Visualizar espacio después de PCA
            if save_plots and win == 0:
                plot_feature_space(
                    X_csp, y, 
                    title=f'Espacio de características CSP+PCA (Ventana {win+1})\n{n_pca_components} componentes',
                    save_path=f'{plot_dir}/csp_win{win+1}_after_pca.png'
                )
                
                # Gráfico de varianza explicada
                plt.figure(figsize=(8, 5))
                plt.bar(range(1, len(pca.explained_variance_ratio_)+1), pca.explained_variance_ratio_,
                       alpha=0.5, align='center', label='Varianza individual')
                plt.step(range(1, len(pca.explained_variance_ratio_)+1), np.cumsum(pca.explained_variance_ratio_),
                         where='mid', label='Varianza acumulada')
                plt.ylabel('Ratio de varianza explicada')
                plt.xlabel('Componentes principales')
                plt.title(f'Varianza explicada por componentes PCA (Ventana {win+1})')
                plt.legend(loc='best')
                plt.savefig(f'{plot_dir}/pca_variance_win{win+1}.png')
                plt.close()
        
        features_by_window[win] = X_csp
    
    X_tvlda = np.stack(features_by_window, axis=2)  # (n_trials, n_features, n_windows)
    return X_tvlda

def evaluate_model(X_train, y_train, X_test, y_test):
    n_trials_train, n_features, n_windows = X_train.shape
    n_trials_test = X_test.shape[0]

    lda_models = []
    scores_train = []
    scores_test = []
    
    # Entrenar un LDA por ventana
    for win in range(n_windows):
        lda = LinearDiscriminantAnalysis()
        lda.fit(X_train[:, :, win], y_train)
        lda_models.append(lda)
        
        # Obtener scores (decision_function o predict_proba)
        if hasattr(lda, 'decision_function'):
            score_tr = lda.decision_function(X_train[:, :, win])
            score_te = lda.decision_function(X_test[:, :, win])
        else:
            score_tr = lda.predict_proba(X_train[:, :, win])
            score_te = lda.predict_proba(X_test[:, :, win])
        
        scores_train.append(score_tr)
        scores_test.append(score_te)
    
    # Fusionar los scores sumando
    fused_train_scores = np.sum(scores_train, axis=0)
    fused_test_scores = np.sum(scores_test, axis=0)
    print(f"fused_test_scores.shape: {fused_test_scores.shape}")

    # --- CORRECCIÓN aquí ---
    if fused_test_scores.ndim == 1:
        fused_test_scores = np.stack([-fused_test_scores, fused_test_scores], axis=1)
    # ------------------------

    # Predicción: clase con mayor score
    y_pred = np.argmax(fused_test_scores, axis=1)
    y_pred = lda_models[0].classes_[y_pred]  # Mapear a nombre de la clase original

    return {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, average='weighted', zero_division=0),
        'recall': recall_score(y_test, y_pred, average='weighted', zero_division=0),
        'f1_score': f1_score(y_test, y_pred, average='weighted', zero_division=0),
        'support_test': len(y_test),
        'lda_models': lda_models  # Devuelve también los LDA entrenados
    }

def tvlda_evaluation(X, y, subject_ids, save_path='TVLDAMetrics'):
    os.makedirs(save_path, exist_ok=True)
    all_metrics = []
    
    # Evaluación Intrasujeto
    print("\n=== Evaluación Intrasujeto (Sólo Cross-Validation) ===")
    unique_subjects = np.unique(subject_ids)
    
    for subj in unique_subjects:
        subj_mask = (subject_ids == subj)
        X_subj = X[subj_mask]
        y_subj = y[subj_mask]
        
        if len(np.unique(y_subj)) < 2:
            continue
            
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_metrics = []
        
        for fold, (train_idx, val_idx) in enumerate(skf.split(X_subj, y_subj)):
            X_tr, X_val = X_subj[train_idx], X_subj[val_idx]
            y_tr, y_val = y_subj[train_idx], y_subj[val_idx]
            
            metrics = evaluate_model(X_tr, y_tr, X_val, y_val)
            cv_metrics.append(metrics['accuracy'])
            
            all_metrics.append({
                'subject': subj, 'fold': f'CV_{fold}', 'split': 'train_val',
                'accuracy': metrics['accuracy'], 'precision': metrics['precision'],
                'recall': metrics['recall'], 'f1_score': metrics['f1_score'],
                'support': metrics['support_test'], 'eval_type': 'intra',
                'notes': 'Cross-validation'
            })
        
        print(f"Sujeto {subj}: CV Accuracy {np.mean(cv_metrics):.2f} ± {np.std(cv_metrics):.2f}")
    
    # Evaluación Intersujeto (LOSO)
    print("\n=== Evaluación Intersujeto (LOSO con CV en train) ===")
    logo = LeaveOneGroupOut()
    
    for fold, (train_idx, test_idx) in enumerate(logo.split(X, y, groups=subject_ids)):
        test_subject = subject_ids[test_idx[0]]
        X_test, y_test = X[test_idx], y[test_idx]
        X_train, y_train = X[train_idx], y[train_idx]
        
        # CV dentro del entrenamiento si quieres, o puedes entrenar directo
        metrics = evaluate_model(X_train, y_train, X_test, y_test)
        
        all_metrics.append({
            'subject': test_subject, 'fold': fold, 'split': 'test',
            'accuracy': metrics['accuracy'], 'precision': metrics['precision'],
            'recall': metrics['recall'], 'f1_score': metrics['f1_score'],
            'support': metrics['support_test'], 'eval_type': 'inter',
            'notes': 'LOSO evaluation'
        })
        
        print(f"Fold {fold} (Test Sujeto {test_subject}): Test Accuracy {metrics['accuracy']:.2f}")
    
    # Guardar resultados
    df_metrics = pd.DataFrame(all_metrics)
    df_metrics.to_csv(os.path.join(save_path, 'tvlda_metrics_1020channel.csv'), index=False)
    
    return df_metrics


def main():
    # 1. Ruta a tu archivo .mat
    file_path = 'datos_channel_select1020.mat'
    datos = load_mat_data(file_path)

    # 2. Extraer datos y etiquetas
    X1, y1, s1 = prepare_data(datos['task1'], label=0)
    X2, y2, s2 = prepare_data(datos['task2'], label=1)

    # 3. Concatenar todo
    X_all = np.concatenate([X1, X2], axis=0)
    y_all = np.concatenate([y1, y2], axis=0)
    subject_ids = np.concatenate([s1, s2], axis=0)

    # 4. Transponer a (channels, samples, trials)
    X_all = np.transpose(X_all, (1, 2, 0))

    # 5. Extraer CSP + PCA por ventana con visualización
    X_tvlda = extract_csp_per_window(
        X_all, y_all,
        n_windows=6,
        n_csp_components=8,
        apply_pca=True,
        n_pca_components=4,
        save_plots=True
    )

    # 6. Evaluaciones combinadas
    print("\n=== Evaluaciones Intra e Intersujeto ===")
    all_metrics = tvlda_evaluation(X_tvlda, y_all, subject_ids)

if __name__ == "__main__":
    main()