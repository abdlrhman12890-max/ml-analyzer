from django.shortcuts import render
from django.http import HttpResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_POST

from rest_framework.decorators import api_view
from rest_framework.response import Response

import pandas as pd
import numpy as np
import json
import io
import secrets
import tempfile, os
import requests as http_requests
import subprocess
import sys
import shutil

from django.conf import settings

from sklearn.ensemble import (
    RandomForestClassifier, RandomForestRegressor,
    GradientBoostingClassifier, GradientBoostingRegressor,
    AdaBoostClassifier, AdaBoostRegressor,
    ExtraTreesClassifier, ExtraTreesRegressor
)
from sklearn.linear_model import (
    LogisticRegression, LinearRegression, Ridge, Lasso
)
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_classif, f_regression
from sklearn.metrics import (
    accuracy_score, f1_score,
    confusion_matrix, roc_curve, auc, r2_score
)

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
from reportlab.lib.units import cm
from . import executor_policy
from reportlab.graphics.shapes import Drawing, Rect, String, Line


# ============================================================
# Global Context
# ============================================================
_analysis_context = {}


# ============================================================
# Dashboard View
# ============================================================
def dashboard(request):
    exec_enabled = _executor_enabled()
    exec_token = ''
    if exec_enabled:
        exec_token = secrets.token_urlsafe(32)
        request.session['exec_token'] = exec_token
    return render(request, 'dashboard/index.html', {
        'exec_enabled': exec_enabled,
        'exec_token': exec_token,
        'exec_timeout': _executor_timeout(),
    })


# ============================================================
# Analyze Dataset Endpoint
# ============================================================
@api_view(['POST'])
def analyze_dataset(request):
    try:
        file = request.FILES.get('file')
        if not file:
            return Response({'error': 'مفيش ملف اتبعت'}, status=400)

        df = pd.read_csv(file)

        _dataset_tmp = tempfile.NamedTemporaryFile(
            mode='w', suffix='.csv', delete=False, encoding='utf-8'
        )
        df.to_csv(_dataset_tmp.name, index=False)
        _dataset_tmp.close()
        _analysis_context['dataset_path'] = _dataset_tmp.name
        _analysis_context['columns_list'] = df.columns.tolist()
        _analysis_context['chat_outputs'] = []

        rows, cols = df.shape
        missing_percent = round((df.isnull().sum().sum() / (rows * cols)) * 100, 1)
        target_col = df.columns[-1]

        X_raw = df.drop(columns=[target_col])
        cols_to_drop = [col for col in X_raw.columns
                        if any(w in col.lower() for w in
                               ['rank', '_id', 'index', 'na_sales', 'eu_sales', 'jp_sales', 'other_sales'])]
        if cols_to_drop:
            X_raw = X_raw.drop(columns=cols_to_drop)

        y_raw = df[target_col]
        mask  = y_raw.notna()
        X_raw = X_raw[mask].reset_index(drop=True)
        y_raw = y_raw[mask].reset_index(drop=True)

        is_classification = y_raw.nunique() <= 15

        le_target = LabelEncoder()
        if is_classification and y_raw.dtype == 'object':
            y_raw = pd.Series(le_target.fit_transform(y_raw.astype(str)))

        outliers_removed = 0
        if not is_classification:
            Q1, Q3 = y_raw.quantile(0.25), y_raw.quantile(0.75)
            IQR    = Q3 - Q1
            mask_o = (y_raw >= Q1 - 1.5*IQR) & (y_raw <= Q3 + 1.5*IQR)
            outliers_removed = int((~mask_o).sum())
            X_raw  = X_raw[mask_o].reset_index(drop=True)
            y_raw  = y_raw[mask_o].reset_index(drop=True)

            for col in X_raw.select_dtypes(include=np.number).columns:
                q1c, q3c = X_raw[col].quantile(0.25), X_raw[col].quantile(0.75)
                iqrc = q3c - q1c
                if iqrc == 0:
                    continue
                mc    = (X_raw[col] >= q1c - 1.5*iqrc) & (X_raw[col] <= q3c + 1.5*iqrc)
                X_raw = X_raw[mc].reset_index(drop=True)
                y_raw = y_raw[mc].reset_index(drop=True)

        cat_cols       = X_raw.select_dtypes(include='object').columns.tolist()
        high_card_cols = [c for c in cat_cols if X_raw[c].nunique() > 20]
        low_card_cols  = [c for c in cat_cols if X_raw[c].nunique() <= 20]

        for col in high_card_cols:
            X_raw[col] = X_raw.groupby(col)[col].transform(
                lambda x: y_raw.loc[x.index].mean()
            )

        le = LabelEncoder()
        for col in low_card_cols:
            X_raw[col] = le.fit_transform(X_raw[col].astype(str))

        num_cols_all = X_raw.select_dtypes(include=np.number).columns.tolist()
        if num_cols_all:
            X_raw[num_cols_all] = SimpleImputer(strategy='mean').fit_transform(X_raw[num_cols_all])

        remaining_cat = X_raw.select_dtypes(include='object').columns.tolist()
        if remaining_cat:
            X_raw[remaining_cat] = SimpleImputer(strategy='most_frequent').fit_transform(X_raw[remaining_cat])
            for col in remaining_cat:
                X_raw[col] = le.fit_transform(X_raw[col].astype(str))

        if not is_classification and y_raw.max() > 1000:
            y_raw = np.log1p(y_raw)

        new_features = []
        num_cols_fe  = X_raw.select_dtypes(include=np.number).columns.tolist()
        if len(num_cols_fe) >= 2:
            for i in range(min(3, len(num_cols_fe))):
                for j in range(i+1, min(4, len(num_cols_fe))):
                    ca, cb = num_cols_fe[i], num_cols_fe[j]
                    for nc, val in [(f'{ca}_x_{cb}', X_raw[ca]*X_raw[cb]),
                                    (f'{ca}_div_{cb}', X_raw[ca]/X_raw[cb].replace(0, np.nan))]:
                        X_raw[nc] = val.replace([np.inf,-np.inf], np.nan).fillna(0)
                        new_features.append(nc)

        scaler   = StandardScaler()
        X_scaled = scaler.fit_transform(X_raw)
        X        = pd.DataFrame(X_scaled, columns=X_raw.columns)
        y        = pd.Series(y_raw.values if hasattr(y_raw, 'values') else y_raw)

        k        = min(10, X.shape[1])
        selector = SelectKBest(score_func=f_classif if is_classification else f_regression, k=k)
        X_sel    = selector.fit_transform(X, y)
        X        = pd.DataFrame(X_sel, columns=X.columns[selector.get_support()].tolist())

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        if is_classification:
            models = {
                'Random Forest':       RandomForestClassifier(n_estimators=100, random_state=42),
                'Gradient Boosting':   GradientBoostingClassifier(n_estimators=100, random_state=42),
                'AdaBoost':            AdaBoostClassifier(n_estimators=100, random_state=42),
                'Extra Trees':         ExtraTreesClassifier(n_estimators=100, random_state=42),
                'Decision Tree':       DecisionTreeClassifier(random_state=42),
                'Logistic Regression': LogisticRegression(max_iter=1000),
                'KNN':                 KNeighborsClassifier(n_neighbors=5),
                'SVM':                 SVC(probability=True, random_state=42),
                'Naive Bayes':         GaussianNB(),
            }
        else:
            models = {
                'Random Forest':     RandomForestRegressor(n_estimators=100, random_state=42),
                'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
                'AdaBoost':          AdaBoostRegressor(n_estimators=100, random_state=42),
                'Extra Trees':       ExtraTreesRegressor(n_estimators=100, random_state=42),
                'Decision Tree':     DecisionTreeRegressor(random_state=42),
                'Linear Regression': LinearRegression(),
                'Ridge':             Ridge(),
                'Lasso':             Lasso(),
                'KNN':               KNeighborsRegressor(n_neighbors=5),
            }

        best_model_name, best_score, best_model, all_scores = None, -1, None, {}

        for name, model in models.items():
            try:
                model.fit(X_train, y_train)
                preds = model.predict(X_test)
                if is_classification:
                    acc = accuracy_score(y_test, preds)
                    f1  = f1_score(y_test, preds, average='weighted')
                    fs  = 0.7*f1 + 0.3*acc
                    all_scores[name] = {'f1': round(f1*100,1), 'accuracy': round(acc*100,1), 'final_score': round(fs*100,1)}
                else:
                    r2 = r2_score(y_test, preds)
                    fs = max(0, r2)
                    all_scores[name] = {'r2': round(r2*100,1), 'final_score': round(fs*100,1)}
                if fs > best_score:
                    best_score, best_model_name, best_model = fs, name, model
            except Exception:
                continue

        if hasattr(best_model, 'feature_importances_'):
            imps = best_model.feature_importances_
        elif hasattr(best_model, 'coef_'):
            imps = np.abs(best_model.coef_).flatten()[:len(X.columns)]
        else:
            imps = [1/len(X.columns)] * len(X.columns)

        feature_importance = [
            {'feature': col, 'importance': round(float(imp), 4)}
            for col, imp in sorted(zip(X.columns, imps), key=lambda x: -x[1])
        ][:5]

        conf_matrix = None
        if is_classification:
            conf_matrix = confusion_matrix(y_test, best_model.predict(X_test)).tolist()

        roc_data = None
        if is_classification and y.nunique() == 2 and hasattr(best_model, 'predict_proba'):
            y_prob      = best_model.predict_proba(X_test)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            roc_data    = {'fpr': fpr.tolist(), 'tpr': tpr.tolist(), 'auc': round(auc(fpr, tpr), 2)}

        best_scores = all_scores.get(best_model_name, {})

        _analysis_context.update({
            'rows': rows, 'columns': cols,
            'missing_percent': missing_percent,
            'target_column': target_col,
            'best_model': best_model_name,
            'accuracy': best_scores.get('accuracy'),
            'r2_score': best_scores.get('r2'),
            'problem_type': 'classification' if is_classification else 'regression',
            'feature_importance': feature_importance,
        })

        return Response({
            'rows': rows, 'columns': cols,
            'missing_percent': missing_percent,
            'target_column': target_col,
            'best_model': best_model_name,
            'accuracy': best_scores.get('accuracy'),
            'f1_score': best_scores.get('f1'),
            'r2_score': best_scores.get('r2'),
            'final_score': best_scores.get('final_score'),
            'problem_type': 'classification' if is_classification else 'regression',
            'outliers_removed': outliers_removed,
            'new_features_added': new_features,
            'all_models_scores': all_scores,
            'preprocessing': [
                'Missing Value Imputation (Mean for numbers / Mode for text)',
                f'Outlier Removal using IQR Method -- removed {outliers_removed} rows',
                f'High Cardinality Encoding: Target Encoding for {len(high_card_cols)} columns',
                f'Low Cardinality Encoding: Label Encoding for {len(low_card_cols)} columns',
                f'Feature Engineering: {len(new_features)} new features created (Multiply + Ratio)',
                f'Feature Selection: kept best {k} features out of {X_raw.shape[1]}',
                'Log Transform on target (if values > 1000)',
                'Feature Scaling using StandardScaler',
            ],
            'feature_importance': feature_importance,
            'confusion_matrix': conf_matrix,
            'roc_curve': roc_data,
        })

    except Exception as e:
        return Response({'error': str(e)}, status=500)


# ============================================================
# PDF Helpers
# ============================================================
def _bar_chart(all_scores, best_model, score_key='final_score', bg='#f8fafc'):
    names  = list(all_scores.keys())
    values = [float(all_scores[m].get(score_key, 0) or 0) for m in names]

    W, H   = 16*cm, 7*cm
    ml, mb = 1.8*cm, 1.5*cm
    pw     = W - ml - 0.4*cm
    ph     = H - mb - 0.9*cm

    d = Drawing(W, H)
    d.add(Rect(0, 0, W, H, fillColor=colors.HexColor(bg),
               strokeColor=colors.HexColor('#e2e8f0'), strokeWidth=1))

    for pct in [0, 25, 50, 75, 100]:
        yp = mb + (pct/100)*ph
        d.add(Line(ml, yp, ml+pw, yp, strokeColor=colors.HexColor('#e2e8f0'), strokeWidth=0.5))
        d.add(String(ml-4, yp-3, f'{pct}%', fontSize=6,
                     fillColor=colors.HexColor('#94a3b8'), textAnchor='end'))

    d.add(Line(ml, mb, ml,    mb+ph, strokeColor=colors.HexColor('#94a3b8'), strokeWidth=1))
    d.add(Line(ml, mb, ml+pw, mb,    strokeColor=colors.HexColor('#94a3b8'), strokeWidth=1))

    n       = len(names)
    gap     = 0.1*cm
    bw      = (pw - gap*(n+1)) / n
    palette = ['#2563eb','#7c3aed','#059669','#dc2626','#d97706',
               '#0891b2','#be185d','#65a30d','#9333ea']

    for i, (name, val) in enumerate(zip(names, values)):
        x  = ml + gap + i*(bw+gap)
        bh = (val/100)*ph
        fc = colors.HexColor('#f59e0b') if name == best_model \
             else colors.HexColor(palette[i % len(palette)])
        d.add(Rect(x, mb, bw, bh, fillColor=fc, strokeColor=colors.white, strokeWidth=0.5))
        if val > 0:
            d.add(String(x+bw/2, mb+bh+2, f'{val}%', fontSize=5.5,
                         fillColor=colors.HexColor('#1e3a5f'),
                         textAnchor='middle', fontName='Helvetica-Bold'))
        d.add(String(x+bw/2, mb-17, name[:9], fontSize=5.5,
                     fillColor=colors.HexColor('#475569'), textAnchor='middle'))
    return d


def _feat_chart(feature_importance):
    W, H     = 16*cm, 5*cm
    label_w  = 4*cm
    bar_area = W - label_w - 1.2*cm
    n        = len(feature_importance)
    row_h    = (H - 0.6*cm) / n if n else 1
    max_imp  = float(feature_importance[0]['importance']) if feature_importance else 1
    if max_imp == 0: max_imp = 1

    d = Drawing(W, H)
    d.add(Rect(0, 0, W, H, fillColor=colors.HexColor('#f8fafc'),
               strokeColor=colors.HexColor('#e2e8f0'), strokeWidth=1))

    fi_colors = ['#ef4444','#3b82f6','#22c55e','#a855f7','#f97316']

    for i, f in enumerate(feature_importance):
        imp     = float(f['importance'])
        bar_len = (imp / max_imp) * bar_area
        y       = H - 0.3*cm - (i+1)*row_h + 0.05*cm
        bh      = row_h * 0.55
        d.add(Rect(label_w, y, bar_len, bh,
                   fillColor=colors.HexColor(fi_colors[i % len(fi_colors)]),
                   strokeColor=colors.white, strokeWidth=0.5))
        d.add(String(label_w-5, y+bh*0.2, f['feature'][:16], fontSize=7,
                     fillColor=colors.HexColor('#1e3a5f'), textAnchor='end',
                     fontName='Helvetica-Bold'))
        d.add(String(label_w+bar_len+4, y+bh*0.2, str(f['importance']), fontSize=7,
                     fillColor=colors.HexColor('#475569'), textAnchor='start'))
    return d


def _roc_chart(roc_data):
    W, H   = 12*cm, 8*cm
    ml, mb = 1.2*cm, 1.2*cm
    pw     = W - ml - 0.5*cm
    ph     = H - mb - 0.5*cm

    d = Drawing(W, H)
    d.add(Rect(ml, mb, pw, ph, fillColor=colors.HexColor('#f8fafc'),
               strokeColor=colors.HexColor('#e2e8f0'), strokeWidth=1))

    for v in [0.25, 0.5, 0.75]:
        d.add(Line(ml+v*pw, mb, ml+v*pw, mb+ph,
                   strokeColor=colors.HexColor('#e2e8f0'), strokeWidth=0.5))
        d.add(Line(ml, mb+v*ph, ml+pw, mb+v*ph,
                   strokeColor=colors.HexColor('#e2e8f0'), strokeWidth=0.5))

    d.add(Line(ml, mb, ml+pw, mb+ph, strokeColor=colors.HexColor('#94a3b8'),
               strokeWidth=1, strokeDashArray=[4, 3]))

    fpr_list = roc_data.get('fpr', [])
    tpr_list = roc_data.get('tpr', [])
    auc_val  = roc_data.get('auc', 0)

    if len(fpr_list) > 1:
        step = max(1, len(fpr_list) // 80)
        pts  = [(ml + fpr_list[k]*pw, mb + tpr_list[k]*ph)
                for k in range(0, len(fpr_list), step)]
        for k in range(len(pts)-1):
            d.add(Line(pts[k][0], pts[k][1], pts[k+1][0], pts[k+1][1],
                       strokeColor=colors.HexColor('#ef4444'), strokeWidth=2))

    bx, by = ml+pw*0.52, mb+ph*0.08
    d.add(Rect(bx, by, 2.8*cm, 0.65*cm,
               fillColor=colors.HexColor('#2563eb'),
               strokeColor=colors.HexColor('#2563eb'), rx=4, ry=4))
    d.add(String(bx+1.4*cm, by+0.18*cm, f'AUC = {auc_val}', fontSize=9,
                 fillColor=colors.white, textAnchor='middle', fontName='Helvetica-Bold'))

    for v, lbl in [(0,'0'),(0.25,'0.25'),(0.5,'0.5'),(0.75,'0.75'),(1.0,'1.0')]:
        d.add(String(ml+v*pw, mb-14, lbl, fontSize=6,
                     fillColor=colors.HexColor('#94a3b8'), textAnchor='middle'))
        d.add(String(ml-8, mb+v*ph-3, lbl, fontSize=6,
                     fillColor=colors.HexColor('#94a3b8'), textAnchor='end'))

    d.add(String(ml+pw/2, 2, 'False Positive Rate', fontSize=7,
                 fillColor=colors.HexColor('#64748b'), textAnchor='middle'))
    return d


# ============================================================
# PDF Report Endpoint
# ============================================================
@csrf_exempt
@require_POST
def generate_report(request):
    try:
        data = json.loads(request.body)

        buf = io.BytesIO()
        doc = SimpleDocTemplate(buf, pagesize=A4,
                                rightMargin=2*cm, leftMargin=2*cm,
                                topMargin=2*cm,  bottomMargin=2*cm)

        S = getSampleStyleSheet()
        def ps(name, base, **kw):
            return ParagraphStyle(name, parent=S[base], **kw)

        title_s  = ps('TT', 'Title',    fontSize=24, fontName='Helvetica-Bold',
                       textColor=colors.HexColor('#1e3a5f'), spaceAfter=8)
        head_s   = ps('HH', 'Heading2', fontSize=14, fontName='Helvetica-Bold',
                       textColor=colors.HexColor('#2563eb'), spaceBefore=16, spaceAfter=8)
        normal_s = ps('NN', 'Normal',   fontSize=10,
                       textColor=colors.HexColor('#334155'), spaceAfter=4, leading=16)
        label_s  = ps('LL', 'Normal',   fontSize=9,
                       textColor=colors.HexColor('#64748b'), spaceAfter=2)

        all_scores   = data.get('all_models_scores', {})
        problem_type = data.get('problem_type', 'regression')
        best_model   = data.get('best_model', '')
        best_scores  = all_scores.get(best_model, {})

        story = []

        story += [
            Paragraph("Smart ML Dataset Analyzer", title_s),
            Paragraph("Automated Machine Learning Report", label_s),
            HRFlowable(width="100%", thickness=2, color=colors.HexColor('#2563eb')),
            Spacer(1, 0.4*cm),
        ]

        story.append(Paragraph("1. Dataset Overview", head_s))
        ov = Table([
            ['Metric', 'Value'],
            ['Total Rows',       str(data.get('rows','N/A'))],
            ['Total Columns',    str(data.get('columns','N/A'))],
            ['Missing Values',   f"{data.get('missing_percent','N/A')}%"],
            ['Target Column',    str(data.get('target_column','N/A'))],
            ['Problem Type',     str(data.get('problem_type','N/A')).upper()],
            ['Outliers Removed', str(data.get('outliers_removed', 0))],
        ], colWidths=[8*cm, 8*cm])
        ov.setStyle(TableStyle([
            ('BACKGROUND',    (0,0),(-1,0), colors.HexColor('#2563eb')),
            ('TEXTCOLOR',     (0,0),(-1,0), colors.white),
            ('FONTNAME',      (0,0),(-1,0), 'Helvetica-Bold'),
            ('FONTSIZE',      (0,0),(-1,0), 11),
            ('ALIGN',         (0,0),(-1,-1),'CENTER'),
            ('VALIGN',        (0,0),(-1,-1),'MIDDLE'),
            ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#f8fafc'),colors.white]),
            ('GRID',          (0,0),(-1,-1), 0.5, colors.HexColor('#e2e8f0')),
            ('ROWHEIGHT',     (0,0),(-1,-1), 0.7*cm),
            ('FONTNAME',      (0,1),(0,-1), 'Helvetica-Bold'),
            ('TEXTCOLOR',     (0,1),(0,-1), colors.HexColor('#1e3a5f')),
        ]))
        story += [ov, Spacer(1, 0.4*cm)]

        story.append(Paragraph("2. Preprocessing Steps", head_s))
        for i, step in enumerate(data.get('preprocessing', []), 1):
            story.append(Paragraph(f"  {i}. {step}", normal_s))
        story.append(Spacer(1, 0.3*cm))

        story.append(Paragraph("3. Models Comparison", head_s))
        if all_scores:
            if problem_type == 'classification':
                tbl = [['Model','Accuracy %','F1 Score %','Final Score %','Status']]
                cw  = [5.5*cm, 3*cm, 3*cm, 3*cm, 2.5*cm]
                for name, sc in all_scores.items():
                    tbl.append([name, str(sc.get('accuracy','N/A')),
                                str(sc.get('f1','N/A')), str(sc.get('final_score','N/A')),
                                '* BEST' if name==best_model else ''])
            else:
                tbl = [['Model','R2 Score %','Final Score %','Status']]
                cw  = [6*cm, 4*cm, 4*cm, 3*cm]
                for name, sc in all_scores.items():
                    tbl.append([name, str(sc.get('r2','N/A')),
                                str(sc.get('final_score','N/A')),
                                '* BEST' if name==best_model else ''])

            best_idx = list(all_scores.keys()).index(best_model)+1 \
                       if best_model in all_scores else -1
            ts = [
                ('BACKGROUND',(0,0),(-1,0), colors.HexColor('#1e3a5f')),
                ('TEXTCOLOR', (0,0),(-1,0), colors.white),
                ('FONTNAME',  (0,0),(-1,0), 'Helvetica-Bold'),
                ('FONTSIZE',  (0,0),(-1,-1), 9),
                ('ALIGN',     (0,0),(-1,-1),'CENTER'),
                ('VALIGN',    (0,0),(-1,-1),'MIDDLE'),
                ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#f8fafc'),colors.white]),
                ('GRID',      (0,0),(-1,-1), 0.5, colors.HexColor('#e2e8f0')),
                ('ROWHEIGHT', (0,0),(-1,-1), 0.65*cm),
            ]
            if best_idx > 0:
                ts += [
                    ('BACKGROUND',(0,best_idx),(-1,best_idx), colors.HexColor('#dbeafe')),
                    ('FONTNAME',  (0,best_idx),(-1,best_idx), 'Helvetica-Bold'),
                    ('TEXTCOLOR', (-1,best_idx),(-1,best_idx), colors.HexColor('#2563eb')),
                ]
            mt = Table(tbl, colWidths=cw)
            mt.setStyle(TableStyle(ts))
            story.append(mt)
        story.append(Spacer(1, 0.4*cm))

        story.append(Paragraph("4. Models Score Chart", head_s))
        if all_scores:
            story.append(_bar_chart(all_scores, best_model, 'final_score', '#f8fafc'))
        story.append(Spacer(1, 0.3*cm))

        if problem_type == 'classification' and all_scores:
            story.append(Paragraph("5. F1 Score Comparison Chart", head_s))
            story.append(_bar_chart(all_scores, best_model, 'f1', '#f0fdf4'))
            story.append(Spacer(1, 0.3*cm))

        story.append(Paragraph("6. Best Model Details", head_s))
        story.append(Paragraph(f"Selected Model: <b>{best_model}</b>", normal_s))
        story.append(Paragraph("Selection Criteria: 70% F1 Score + 30% Accuracy", normal_s))
        if problem_type == 'classification':
            story.append(Paragraph(f"Accuracy: <b>{best_scores.get('accuracy','N/A')}%</b>", normal_s))
            story.append(Paragraph(f"F1 Score: <b>{best_scores.get('f1','N/A')}%</b>", normal_s))
            story.append(Paragraph(f"Final Score: <b>{best_scores.get('final_score','N/A')}%</b>", normal_s))
        else:
            story.append(Paragraph(f"R2 Score: <b>{best_scores.get('r2','N/A')}%</b>", normal_s))
            story.append(Paragraph(f"Final Score: <b>{best_scores.get('final_score','N/A')}%</b>", normal_s))
        story.append(Spacer(1, 0.3*cm))

        story.append(Paragraph("7. Top 5 Feature Importance", head_s))
        fi = data.get('feature_importance', [])
        if fi:
            fd = [['Feature', 'Importance Score']]
            for f in fi:
                fd.append([f['feature'], str(f['importance'])])
            ft = Table(fd, colWidths=[10*cm, 6*cm])
            ft.setStyle(TableStyle([
                ('BACKGROUND',(0,0),(-1,0), colors.HexColor('#2563eb')),
                ('TEXTCOLOR', (0,0),(-1,0), colors.white),
                ('FONTNAME',  (0,0),(-1,0), 'Helvetica-Bold'),
                ('FONTSIZE',  (0,0),(-1,-1), 10),
                ('ALIGN',     (0,0),(-1,-1),'CENTER'),
                ('VALIGN',    (0,0),(-1,-1),'MIDDLE'),
                ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#f8fafc'),colors.white]),
                ('GRID',      (0,0),(-1,-1), 0.5, colors.HexColor('#e2e8f0')),
                ('ROWHEIGHT', (0,0),(-1,-1), 0.7*cm),
            ]))
            story.append(ft)
            story.append(Spacer(1, 0.3*cm))
            story.append(_feat_chart(fi))
            story.append(Spacer(1, 0.3*cm))

        cm_data = data.get('confusion_matrix')
        if cm_data:
            story.append(Paragraph("8. Confusion Matrix", head_s))
            cmt = Table([
                ['', 'Predicted: No', 'Predicted: Yes'],
                ['Actual: No',  str(cm_data[0][0]), str(cm_data[0][1])],
                ['Actual: Yes', str(cm_data[1][0]), str(cm_data[1][1])],
            ], colWidths=[5*cm, 5*cm, 5*cm])
            cmt.setStyle(TableStyle([
                ('BACKGROUND',(0,0),(-1,0), colors.HexColor('#1e3a5f')),
                ('BACKGROUND',(0,0),(0,-1), colors.HexColor('#1e3a5f')),
                ('TEXTCOLOR', (0,0),(-1,0), colors.white),
                ('TEXTCOLOR', (0,0),(0,-1), colors.white),
                ('FONTNAME',  (0,0),(-1,-1),'Helvetica-Bold'),
                ('FONTSIZE',  (0,0),(-1,-1), 11),
                ('ALIGN',     (0,0),(-1,-1),'CENTER'),
                ('VALIGN',    (0,0),(-1,-1),'MIDDLE'),
                ('BACKGROUND',(1,1),(1,1), colors.HexColor('#1e40af')),
                ('BACKGROUND',(2,2),(2,2), colors.HexColor('#065f46')),
                ('BACKGROUND',(1,2),(1,2), colors.HexColor('#5eead4')),
                ('BACKGROUND',(2,1),(2,1), colors.HexColor('#5eead4')),
                ('TEXTCOLOR', (1,1),(2,2), colors.white),
                ('GRID',      (0,0),(-1,-1), 1, colors.white),
                ('ROWHEIGHT', (0,0),(-1,-1), 1*cm),
            ]))
            story += [cmt, Spacer(1, 0.3*cm)]

        roc_data = data.get('roc_curve')
        if roc_data:
            story.append(Paragraph("9. ROC Curve", head_s))
            auc_val   = roc_data.get('auc', 0)
            auc_label = 'Excellent' if auc_val >= 0.9 else 'Good' if auc_val >= 0.7 else 'Fair'
            story.append(Paragraph(
                f"AUC Score: <b>{auc_val}</b> - <b>{auc_label}</b>", normal_s))
            story += [Spacer(1, 0.2*cm), _roc_chart(roc_data), Spacer(1, 0.3*cm)]

        chat_outputs = data.get('chat_outputs', [])
        if chat_outputs:
            story.append(Paragraph("10. AI Chat - Code Execution Summary", head_s))
            for i, item in enumerate(chat_outputs, 1):
                story.append(Paragraph(f"<b>Execution #{i}</b>", normal_s))
                code_tbl = Table([[item.get('code', '')]], colWidths=[16*cm])
                code_tbl.setStyle(TableStyle([
                    ('BACKGROUND',    (0,0),(-1,-1), colors.HexColor('#0f172a')),
                    ('TEXTCOLOR',     (0,0),(-1,-1), colors.HexColor('#e2e8f0')),
                    ('FONTNAME',      (0,0),(-1,-1), 'Courier'),
                    ('FONTSIZE',      (0,0),(-1,-1), 8),
                    ('LEADING',       (0,0),(-1,-1), 12),
                    ('TOPPADDING',    (0,0),(-1,-1), 8),
                    ('BOTTOMPADDING', (0,0),(-1,-1), 8),
                    ('LEFTPADDING',   (0,0),(-1,-1), 10),
                ]))
                story.append(code_tbl)
                story.append(Spacer(1, 0.15*cm))
                out_tbl = Table([[f"Output:\n{item.get('output', '')}"]],
                                colWidths=[16*cm])
                out_tbl.setStyle(TableStyle([
                    ('BACKGROUND',    (0,0),(-1,-1), colors.HexColor('#052e16')),
                    ('TEXTCOLOR',     (0,0),(-1,-1), colors.HexColor('#4ade80')),
                    ('FONTNAME',      (0,0),(-1,-1), 'Courier'),
                    ('FONTSIZE',      (0,0),(-1,-1), 8),
                    ('LEADING',       (0,0),(-1,-1), 12),
                    ('TOPPADDING',    (0,0),(-1,-1), 8),
                    ('BOTTOMPADDING', (0,0),(-1,-1), 8),
                    ('LEFTPADDING',   (0,0),(-1,-1), 10),
                ]))
                story.append(out_tbl)
                story.append(Spacer(1, 0.3*cm))

        story += [
            HRFlowable(width="100%", thickness=1, color=colors.HexColor('#e2e8f0')),
            Spacer(1, 0.2*cm),
            Paragraph("Generated by Smart ML Dataset Analyzer", label_s),
        ]

        doc.build(story)
        buf.seek(0)
        resp = HttpResponse(buf, content_type='application/pdf')
        resp['Content-Disposition'] = 'attachment; filename="ML_Analysis_Report.pdf"'
        return resp

    except Exception as e:
        return HttpResponse(f'{{"error": "{str(e)}"}}',
                            content_type='application/json', status=500)


# ============================================================
# AI Chat Endpoint
# ============================================================
@api_view(['POST'])
def chat(request):
    try:
        body     = json.loads(request.body)
        user_msg = body.get('message', '')
        history  = body.get('history', [])
        analysis = body.get('analysis', {})

        if analysis:
            _analysis_context.update(analysis)

        ctx = _analysis_context
        system_prompt = f"""You are an AI assistant specialized in data analysis and Machine Learning.
You have the following context about the dataset:
- Rows: {ctx.get('rows', 'N/A')}
- Columns: {ctx.get('columns', 'N/A')}
- Target column: {ctx.get('target_column', 'N/A')}
- Problem type: {ctx.get('problem_type', 'N/A')}
- Best model: {ctx.get('best_model', 'N/A')}
- Score: {ctx.get('accuracy') or ctx.get('r2_score', 'N/A')}%
- Top features: {ctx.get('feature_importance', [])}

If the user asks for Python code, put it in one ```python code block.
Nothing runs by itself: the user sees a Run button, and the code only runs if he presses it.
Rules for the code you write:
- The dataset is already loaded as `df` (a pandas DataFrame). Work from `df`.
- Allowed imports: pandas, numpy, scikit-learn, scipy, matplotlib, seaborn and the maths/statistics modules. Nothing is installed for you, so do not import anything else.
- Write code that only works with `df` and what it builds itself. Do not read or write files, and do not try to open a connection.
- Keep it short and use print() for the results: it is stopped after {_executor_timeout()} seconds."""

        messages = [{'role': 'system', 'content': system_prompt}]
        for h in history[-10:]:
            messages.append({'role': h['role'], 'content': h['content']})
        messages.append({'role': 'user', 'content': user_msg})

        resp = http_requests.post(
            'http://localhost:11434/api/chat',
            json={
                'model': 'qwen3-coder:latest',
                'messages': messages,
                'stream': False,
                'options': {'temperature': 0.3}
            },
            timeout=250
        )
        resp.raise_for_status()
        ai_reply = resp.json()['message']['content']
        return Response({'reply': ai_reply})

    except Exception as e:
        return Response({'error': str(e)}, status=500)


# ============================================================
# Code Execution — optional, off by default
# ============================================================
# It runs Python on this computer, as the user, so it is a development tool and
# not a service:
#  * off unless ML_ANALYZER_ENABLE_CODE_EXEC=1 is set (see README),
#  * only the page this app served can call it (Origin + page token),
#  * imports are limited to a list of data libraries (executor_policy),
#  * nothing is installed on demand,
#  * the snippet runs in a separate process with a temp folder, a timeout and
#    the brakes in snippet_runner.py.
# Those brakes catch mistakes. They are not a security boundary: the snippet
# runs with the user's permissions, so only code he has read belongs here.
_EXEC_DISABLED_MESSAGE = (
    'Code execution is turned off. It runs Python on this computer, so it only '
    'works in the opt-in development mode: stop the app, set the environment '
    'variable ML_ANALYZER_ENABLE_CODE_EXEC=1, and start it again. '
    'See the README section "Code execution (optional)".'
)

_MAX_OUTPUT_CHARS = 8000


def _executor_enabled():
    return bool(getattr(settings, 'ML_EXECUTOR_ENABLED', False))


def _executor_timeout():
    try:
        value = int(getattr(settings, 'ML_EXECUTOR_TIMEOUT_SECONDS', 20))
    except (TypeError, ValueError):
        value = 20
    return max(1, min(value, 120))


def _allowed_origins():
    origins = getattr(settings, 'ML_EXECUTOR_ALLOWED_ORIGINS', None)
    if not origins:
        origins = ['http://127.0.0.1:8000', 'http://localhost:8000']
    return [str(origin).rstrip('/') for origin in origins]


def _caller_problem(request):
    """Why this request may not use the executor, or None when it may.

    The endpoint exists for the page this app served and nothing else. Another
    website can still make the browser POST here, so two things are checked:
    the browser's own account of where the request came from (Origin, Referer,
    Sec-Fetch-Site), and a random per-page token that lives in the session and
    is printed into the page. Another site can do neither: it cannot read the
    token, and it cannot send the headers of this origin.
    """
    origins = _allowed_origins()

    origin = request.META.get('HTTP_ORIGIN')
    if origin and origin.rstrip('/') not in origins:
        return 'Refused: the request came from another website.'

    fetch_site = request.META.get('HTTP_SEC_FETCH_SITE')
    if fetch_site and fetch_site not in ('same-origin', 'none'):
        return 'Refused: the request came from another website.'

    referer = request.META.get('HTTP_REFERER')
    if referer and not any(referer.startswith(item + '/') for item in origins):
        return 'Refused: the request came from another website.'

    expected = request.session.get('exec_token') if hasattr(request, 'session') else None
    sent = request.META.get('HTTP_X_EXEC_TOKEN') or ''
    if not expected or not sent or not secrets.compare_digest(str(sent), str(expected)):
        return ('Refused: the page token is missing or has expired. '
                'Reload the page and try again.')

    return None


def _snippet_env(workdir):
    """A small environment: nothing from the shell that could leak a secret."""
    keep = ('PATH', 'SYSTEMROOT', 'WINDIR', 'COMSPEC', 'PATHEXT', 'LANG', 'LC_ALL')
    env = {name: os.environ[name] for name in keep if name in os.environ}
    env.update({
        'PYTHONIOENCODING': 'utf-8',
        'PYTHONUTF8': '1',
        'PYTHONDONTWRITEBYTECODE': '1',
        'HOME': workdir,
        'USERPROFILE': workdir,
        'TMPDIR': workdir,
        'TEMP': workdir,
        'TMP': workdir,
        'MPLBACKEND': 'Agg',
        'MPLCONFIGDIR': workdir,
    })
    return env


def _run_snippet(code, dataset_src):
    """Run an already-validated snippet in a separate, guarded process."""
    timeout = _executor_timeout()
    workdir = tempfile.mkdtemp(prefix='ml_snippet_')
    try:
        with open(os.path.join(workdir, 'user_code.py'), 'w', encoding='utf-8') as handle:
            handle.write(code)

        dataset_name = ''
        if dataset_src and os.path.exists(dataset_src):
            dataset_name = 'dataset.csv'
            shutil.copyfile(dataset_src, os.path.join(workdir, dataset_name))

        with open(os.path.join(workdir, 'policy.json'), 'w', encoding='utf-8') as handle:
            json.dump({
                'allowed_imports': sorted(executor_policy.ALLOWED_IMPORTS),
                'preload': executor_policy.collect_imports(code),
                'timeout': timeout,
            }, handle)

        runner = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'snippet_runner.py')
        command = [sys.executable, '-I', '-B', runner, workdir, dataset_name]
        extra = {}
        if os.name == 'nt':
            extra['creationflags'] = 0x08000000  # no console window

        try:
            completed = subprocess.run(
                command,
                cwd=workdir,
                env=_snippet_env(workdir),
                capture_output=True,
                timeout=timeout + 5,
                encoding='utf-8',
                errors='replace',
                **extra
            )
        except subprocess.TimeoutExpired:
            return {
                'output': '',
                'error': f'Stopped: the code ran longer than {timeout} seconds.',
                'warning': '',
                'success': False,
                'timed_out': True,
            }

        output = (completed.stdout or '').strip()
        stderr = (completed.stderr or '').strip()
        success = completed.returncode == 0

        # Libraries write notices to stderr (threadpoolctl reporting OpenMP
        # runtimes, joblib, matplotlib). A run that worked is not an error, so
        # those go out as a note and never as a failure.
        warning, error = '', stderr
        if success:
            warning, error = stderr, ''

        if len(output) > _MAX_OUTPUT_CHARS:
            output = output[:_MAX_OUTPUT_CHARS] + '\n... [output truncated]'
        if len(error) > _MAX_OUTPUT_CHARS:
            error = error[:_MAX_OUTPUT_CHARS] + '\n... [error truncated]'
        if len(warning) > _MAX_OUTPUT_CHARS:
            warning = warning[:_MAX_OUTPUT_CHARS] + '\n... [note truncated]'

        return {
            'output': output,
            'error': error,
            'warning': warning,
            'success': success,
            'timed_out': False,
        }
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


@api_view(['POST'])
def execute_code(request):
    if not _executor_enabled():
        return Response({
            'output': '',
            'error': _EXEC_DISABLED_MESSAGE,
            'success': False,
            'disabled': True,
        }, status=403)

    problem = _caller_problem(request)
    if problem:
        return Response({'output': '', 'error': problem, 'success': False}, status=403)

    try:
        body = json.loads(request.body or '{}')
    except (TypeError, ValueError):
        return Response({'output': '', 'error': 'The request body is not valid JSON.',
                         'success': False}, status=400)

    code = body.get('code', '')
    problem = executor_policy.validate_code(code)
    if problem:
        return Response({'output': '', 'error': problem, 'success': False}, status=400)

    result = _run_snippet(code, _analysis_context.get('dataset_path', ''))

    if result['success'] and result['output']:
        _analysis_context.setdefault('chat_outputs', []).append({
            'code':   code[:300] + ('...' if len(code) > 300 else ''),
            'output': result['output'][:500],
        })

    return Response(result)
