"""Presentation components. Importing this module does not load YOLO or Streamlit."""

from html import escape
import json


def status_html(status):
    style = {'review required': 'review', 'potential violation': 'violation'}.get(status, '')
    return f'<span class="status-pill {style}">{escape(status)}</span>'


def empty_stage(is_video=False):
    import streamlit as st

    title = 'Upload a video to start' if is_video else 'Upload a photo to start'
    description = ('Watch the video with live results, or analyse every frame and download the result video.'
                   if is_video else 'Each worker gets a box: green if a helmet and vest are found, red if one is '
                   'missing, amber if the worker is too far away or hidden to judge.')
    st.markdown(f'''<div class="empty-stage"><div class="eyebrow">NO FILE YET</div>
        <h2>{title}</h2><p>{description}</p>
        <div class="scan-graphic" aria-hidden="true"><div class="person"></div><div class="head"></div>
        <div class="vest"></div><div class="line"></div><div class="label">PERSON · HELMET · VEST</div></div></div>''', unsafe_allow_html=True)


def worker_evidence(assessment):
    import streamlit as st
    from ppe_compliance.rendering import worker_scores

    workers = assessment['workers']
    if not workers:
        st.info('No workers detected. This does not establish an empty or safe scene.')
        return
    status = st.selectbox('Filter worker evidence', ['All workers', 'review required', 'PPE detected', 'potential violation'])
    shown = [w for w in workers if status == 'All workers' or w['status'] == status]
    if not shown:
        st.info('No workers have this status in the current image.')
    for worker in shown:
        with st.container(border=True):
            left, right = st.columns([1, 2])
            left.markdown(f"**{worker['worker_id']}**")
            right.markdown(status_html(worker['status']), unsafe_allow_html=True)
            person, helmet, vest = worker_scores(worker)
            st.caption(f'Person {person} · Helmet {helmet} · Vest {vest}')
            st.write(f"Helmet: **{worker['helmet']['state']}** · Vest: **{worker['vest']['state']}**")
            for reason in worker['reasons']:
                st.caption(reason)


def validation_view(root):
    import streamlit as st

    path = root/'docs/experiments/baseline-002-cpu/validation-metrics.json'
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
        aggregate = data['aggregate']
        cols = st.columns(4)
        for col, label, key in zip(cols, ['Precision', 'Recall', 'mAP @ 0.5', 'mAP @ 0.5:0.95'],
                                   ['metrics/precision(B)', 'metrics/recall(B)', 'metrics/mAP50(B)', 'metrics/mAP50-95(B)']):
            col.metric(label, f'{aggregate[key]*100:.1f}%')
        st.caption('Detector tested on 200 validation images that were not used for training. '
                   'YOLO11 nano, fine-tuned for 30 epochs at 640 px.')
        st.subheader('Results per class')
        st.dataframe([{'Class': row['class'].title(), 'Precision': f"{row['precision']:.1%}",
                       'Recall': f"{row['recall']:.1%}", 'mAP @ 0.5': f"{row['mAP50']:.1%}"}
                      for row in data['per_class']], hide_index=True, width='stretch')
        st.caption('Helmets are the hardest class because they are small in the picture.')
    except (OSError, ValueError, KeyError, TypeError) as error:
        st.warning(f'Model results could not be loaded: {error}')
    st.subheader('Worker-level results')
    st.dataframe([
        {'Test': 'Missing helmets caught (near workers)', 'Result': '85.0%'},
        {'Test': 'Missing vests caught (near workers)', 'Result': '87.7%'},
        {'Test': 'Helmet alarms that were correct', 'Result': '98.8%'},
        {'Test': 'Real Pakistani photos: alarms correct (near workers)', 'Result': '12 of 13'},
        {'Test': 'Real Pakistani photos: workers without PPE shown green', 'Result': '0'},
    ], hide_index=True, width='stretch')
    st.info('Limits: the validation images come from the same sites as the training images, and our real-photo '
            'test is small (62 workers). Distant workers are sent to review, and night CCTV is much less accurate.')
