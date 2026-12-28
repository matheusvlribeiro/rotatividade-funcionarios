"""Página do modelo de rotatividade.

Rodar na raiz: streamlit run aplicacao/app.py --server.address localhost
"""
from pathlib import Path

import pandas as pd
import streamlit as st

from pipeline import ID_COLUMN, NUMERIC_RANGES, REQUIRED_COLUMNS, AttritionModel, InvalidData, validate

APP_DIR = Path(__file__).parent
MAX_ROWS = 5_000
LEAVE, STAY = '🔴 Provável saída', '🟢 Deve ficar'

st.set_page_config(page_title='Quem pode sair?', page_icon='👥', layout='centered')

# só texto fixo aqui: nada vindo do usuário entra em HTML
st.html('''<style>
.block-container {max-width: 860px; padding-top: 2rem;}
.hero {background: linear-gradient(135deg, #1e3a5f, #35618f); color: #fff;
       border-radius: 16px; padding: 28px 32px;}
.hero h1 {color: #fff; margin: 0; padding: 0; font-size: 2rem;}
.hero p {margin: 8px 0 0; opacity: .85;}
</style>
<div class="hero"><h1>Quem pode sair da empresa?</h1>
<p>Descubra quais funcionários têm maior risco de saída, para o RH agir antes.</p></div>''')


@st.cache_resource
def load_model():
    return AttritionModel()


model = load_model()


def classify(proba):
    return LEAVE if proba >= model.threshold else STAY


def show_list(df):
    proba = model.predict_proba(df)
    result = pd.DataFrame({
        'Funcionário': df[ID_COLUMN] if ID_COLUMN in df else range(1, len(df) + 1),
        'Risco de saída': proba,
        'Situação': [classify(p) for p in proba],
    }).sort_values('Risco de saída', ascending=False)

    leaving = int((result['Situação'] == LEAVE).sum())
    a, b, c = st.columns(3)
    a.metric('Funcionários', len(result), border=True)
    b.metric('🔴 Provável saída', leaving, border=True)
    c.metric('🟢 Devem ficar', len(result) - leaving, border=True)

    st.dataframe(result, hide_index=True, column_config={
        'Funcionário': st.column_config.NumberColumn(format='%d'),
        'Risco de saída': st.column_config.ProgressColumn(format='percent', min_value=0, max_value=1),
    })
    st.download_button('Baixar lista', result.to_csv(index=False), 'risco_de_saida.csv',
                       'text/csv', icon=':material/download:')


def spreadsheet():
    uploaded = st.file_uploader('Planilha em CSV, uma linha por funcionário', type='csv')
    left, right = st.columns(2)
    use_example = left.toggle('Testar com um exemplo', disabled=uploaded is not None)
    right.download_button('Baixar modelo de planilha', (APP_DIR / 'exemplo.csv').read_bytes(),
                          'exemplo.csv', 'text/csv', type='tertiary', icon=':material/description:')
    with st.expander('Quais colunas a planilha precisa ter?'):
        st.write(', '.join(REQUIRED_COLUMNS) + f'. Opcional: {ID_COLUMN} (número).')

    source = uploaded if uploaded is not None else (APP_DIR / 'exemplo.csv' if use_example else None)
    if source is None:
        return
    try:
        df = pd.read_csv(source, nrows=MAX_ROWS + 1, encoding='utf-8-sig')
        if len(df) > MAX_ROWS:
            raise InvalidData(f'O limite é de {MAX_ROWS} linhas por arquivo.')
        df = validate(df)
    except InvalidData as error:
        st.error(str(error))
    except (ValueError, UnicodeError):
        # sem repetir o conteúdo do arquivo na mensagem
        st.error('Não foi possível ler o arquivo. Envie um CSV em UTF-8, separado por vírgula.')
    else:
        show_list(df)


def manual():
    values = {}

    def number(column, name, label, default):
        low, high = NUMERIC_RANGES[name]
        values[name] = column.number_input(label, low, high, default, step=1)

    def level(column, name, label, options):
        values[name] = column.select_slider(label, list(options), 3, format_func=options.get)

    satisfaction = {1: 'Baixa', 2: 'Média', 3: 'Alta', 4: 'Muito alta'}
    with st.form('employee', border=False):
        with st.container(border=True):
            st.markdown('**Pessoa**')
            a, b, c = st.columns(3)
            number(a, 'Age', 'Idade', 35)
            values['MaritalStatus'] = b.selectbox(
                'Estado civil', ['Single', 'Married', 'Divorced'],
                format_func={'Single': 'Solteiro', 'Married': 'Casado', 'Divorced': 'Divorciado'}.get)
            number(c, 'DistanceFromHome', 'Distância de casa', 7)
        with st.container(border=True):
            st.markdown('**Cargo e carreira**')
            a, b, c = st.columns(3)
            number(a, 'MonthlyIncome', 'Salário mensal ($)', 5000)
            number(b, 'JobLevel', 'Nível do cargo (1 a 5)', 2)
            number(c, 'StockOptionLevel', 'Opções de ações (0 a 3)', 1)
            number(a, 'TotalWorkingYears', 'Anos de carreira', 10)
            number(b, 'NumCompaniesWorked', 'Empresas anteriores', 2)
            number(c, 'TrainingTimesLastYear', 'Treinamentos no ano', 3)
            number(a, 'YearsAtCompany', 'Anos na empresa', 5)
            number(b, 'YearsInCurrentRole', 'Anos no cargo', 3)
            number(c, 'YearsWithCurrManager', 'Anos com o gestor', 3)
            values['OverTime'] = 'Yes' if st.toggle('Faz hora extra') else 'No'
        with st.container(border=True):
            st.markdown('**Satisfação e desempenho**')
            a, b = st.columns(2)
            level(a, 'JobSatisfaction', 'Satisfação com o trabalho', satisfaction)
            level(b, 'EnvironmentSatisfaction', 'Satisfação com o ambiente', satisfaction)
            level(a, 'RelationshipSatisfaction', 'Satisfação com as relações', satisfaction)
            level(b, 'WorkLifeBalance', 'Equilíbrio vida e trabalho',
                  {1: 'Ruim', 2: 'Regular', 3: 'Bom', 4: 'Ótimo'})
            level(a, 'JobInvolvement', 'Envolvimento', satisfaction)
            level(b, 'PerformanceRating', 'Desempenho',
                  {1: 'Baixo', 2: 'Regular', 3: 'Bom', 4: 'Excelente'})
        submitted = st.form_submit_button('Ver resultado', type='primary', width='stretch')

    if submitted:
        proba = float(model.predict_proba(validate(pd.DataFrame([values])))[0])
        box = st.error if proba >= model.threshold else st.success
        box(f'### {classify(proba)}\nRisco de saída: **{proba:.0%}**')


def savings():
    st.subheader('Quanto a empresa pode economizar por ano', help=(
        'Projeção de um ano para a base usada no projeto, e não para a planilha enviada. '
        'Parte dos acertos do modelo em funcionários que ele não usou para aprender e das '
        'suposições abaixo, que podem ser ajustadas.'))
    values = st.container()
    with st.expander('Ajustar as suposições'):
        action = st.number_input('Custo da ação por funcionário em risco ($)', 0, 1_000_000, 5_000, 500,
                                 help='Quanto a empresa gasta para tentar manter cada pessoa marcada como '
                                      'provável saída: conversa, treinamento, ajuste de salário. O gasto '
                                      'acontece mesmo quando a pessoa não ia sair.')
        maintenance = st.number_input('Manutenção anual do sistema ($)', 0, 10_000_000, 20_000, 1_000,
                                      help='Custo de manter o sistema funcionando por um ano: servidor, '
                                           'atualização do modelo e suporte.')
        retention = st.slider('Das saídas identificadas, quantas o RH consegue evitar',
                              0, 100, 30, format='%d%%',
                              help='De cada 100 pessoas que iam sair e foram identificadas, quantas ficam '
                                   'depois da ação do RH. É uma estimativa, não foi medida.') / 100

    business = model.config['business']

    recall, precision = (model.config['test']['all'][k] for k in ('recall', 'precision'))
    found = recall * business['total_leavers']
    gain = retention * found * business['avg_attrition_cost']
    cost = maintenance + found / precision * action
    with values:
        a, b, c = st.columns(3)
        a.metric('Investimento', f'${cost / 1e6:,.1f} mi', border=True,
                 help='Ações com os funcionários marcados mais a manutenção do sistema.')
        b.metric('Economia líquida', f'${(gain - cost) / 1e6:,.1f} mi', border=True,
                 help='Custo das saídas evitadas menos o investimento. Perder alguém custa de 40% a '
                      '200% do salário anual, conforme o nível do cargo.')
        c.metric('ROI', f'{(gain - cost) / cost:.0%}' if cost else 'sem custo', border=True,
                 help='Economia líquida dividida pelo investimento. 100% quer dizer que, além de '
                      'recuperar o que gastou, a empresa ganhou o mesmo valor.')


st.write('')
mode = st.segmented_control('Como informar os dados?', ['Planilha', 'Preencher manualmente'],
                            default='Planilha', required=True)
if mode == 'Planilha':
    spreadsheet()
else:
    manual()

st.divider()
savings()
