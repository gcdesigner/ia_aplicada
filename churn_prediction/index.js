import tf from '@tensorflow/tfjs-node';
import { users } from './data/users.js';

// Normaliza o valor entre 0 e 1 - range
// Exemplo: valor = 10, min = 0, max = 100 -> 0.1
function normalizeValue(value, min, max) {
    return (value - min) / (max - min) || 1;
}

function makeContext(data) {
    const tempo_assinatura_meses = data.map(user => user.tempo_assinatura_meses);
    const uso_medio_mensal_horas = data.map(user => user.uso_medio_mensal_horas);
    const numero_chamados_suporte = data.map(user => user.numero_chamados_suporte);
    const atraso_pagamento_dias = data.map(user => user.atraso_pagamento_dias);
    const ultima_interacao_dias = data.map(user => user.ultima_interacao_dias);
    const valor_mensal = data.map(user => user.valor_mensal);
    const plano = data.map(user => user.plano);

    const minTempoAssinatura = Math.min(...tempo_assinatura_meses);
    const maxTempoAssinatura = Math.max(...tempo_assinatura_meses);

    const minUsoMedioMensalHoras = Math.min(...uso_medio_mensal_horas);
    const maxUsoMedioMensalHoras = Math.max(...uso_medio_mensal_horas);

    const minNumeroChamadosSuporte = Math.min(...numero_chamados_suporte);
    const maxNumeroChamadosSuporte = Math.max(...numero_chamados_suporte);

    const minAtrasoPagamentoDias = Math.min(...atraso_pagamento_dias);
    const maxAtrasoPagamentoDias = Math.max(...atraso_pagamento_dias);

    const minUltimaInteracaoDias = Math.min(...ultima_interacao_dias);
    const maxUltimaInteracaoDias = Math.max(...ultima_interacao_dias);

    const minValorMensal = Math.min(...valor_mensal);
    const maxValorMensal = Math.max(...valor_mensal);

    const planos = [...new Set(plano)];
    const planosIndex = Object.fromEntries(planos.map((plano, index) => [plano, index]));

    return {
        minTempoAssinatura,
        maxTempoAssinatura,
        minUsoMedioMensalHoras,
        maxUsoMedioMensalHoras,
        minNumeroChamadosSuporte,
        maxNumeroChamadosSuporte,
        minAtrasoPagamentoDias,
        maxAtrasoPagamentoDias,
        minUltimaInteracaoDias,
        maxUltimaInteracaoDias,
        minValorMensal,
        maxValorMensal,
        planos,
        planosIndex,
    }
}

function tensorModel(data, context) {
    const X = [];
    const y = [];

    data.forEach(user => {
        const planoEncoded = Array(context.planos.length).fill(0);
        planoEncoded[context.planosIndex[user.plano]] = 1;

        const features = [
            normalizeValue(user.tempo_assinatura_meses, context.minTempoAssinatura, context.maxTempoAssinatura),
            normalizeValue(user.uso_medio_mensal_horas, context.minUsoMedioMensalHoras, context.maxUsoMedioMensalHoras),
            normalizeValue(user.numero_chamados_suporte, context.minNumeroChamadosSuporte, context.maxNumeroChamadosSuporte),
            normalizeValue(user.atraso_pagamento_dias, context.minAtrasoPagamentoDias, context.maxAtrasoPagamentoDias),
            normalizeValue(user.ultima_interacao_dias, context.minUltimaInteracaoDias, context.maxUltimaInteracaoDias),
            normalizeValue(user.valor_mensal, context.minValorMensal, context.maxValorMensal),
            ...planoEncoded
        ];

        X.push(features);
        y.push([user.cancelou]);
    });

    return {
        xs: tf.tensor2d(X),
        ys: tf.tensor2d(y)
    };
}

async function trainModel(inputShape) {
    const model = tf.sequential();
    
    model.add(tf.layers.dense({ inputShape: [inputShape], units: 16, activation: 'relu' }));
    
    model.add(tf.layers.dense({ units: 8, activation: 'relu' }));

    model.add(tf.layers.dense({
        units: 1,
        activation: 'sigmoid'
    }));
    
    model.compile({ 
        optimizer: 'adam', 
        loss: 'binaryCrossentropy', 
        metrics: ['accuracy'] 
    });
    
    await model.fit(xs, ys, { 
        verbose: 0, 
        epochs: 100, 
        shuffle: true, 
        validationSplit: 0.2, 
        callbacks: { 
            // onEpochEnd: (epoch, logs) => {
            //     console.log(`Epoch ${epoch} - Loss: ${logs.loss}`); 
            // } 
        } 
    })

    return model;
}

async function predictModel(model, novoUsuario) {
    const inputTensor = tf.tensor2d([novoUsuario]);
    const prediction = model.predict(inputTensor);
    const predResult = await prediction.arraySync()[0][0];
    return predResult;
}

const context = makeContext(users)
const { xs, ys } = tensorModel(users, context)
const model = await trainModel(xs.shape[1])

// model.summary();
// const weights = model.getWeights();
// weights.forEach(weight => weight.print());

const bigChurnUserPotential = [
    0.3,    // tempo_assinatura_meses
    0.1,    // uso_medio_mensal_horas
    1,    // numero_chamados_suporte
    1,    // atraso_pagamento_dias
    0.1,    // ultima_interacao_dias
    0.2,    // valor_mensal
    0,      // plano: premium
    0,      // plano: medium
    1       // plano: basic
];

const smallChurnUserPotential = [
    1,    // tempo_assinatura_meses
    1,    // uso_medio_mensal_horas
    0,    // numero_chamados_suporte
    0,    // atraso_pagamento_dias
    1,    // ultima_interacao_dias
    1,    // valor_mensal
    1,      // plano: premium
    0,      // plano: medium
    0      // plano: basic
];

const predResult = await predictModel(model, bigChurnUserPotential);

// Probabilidade de cancelamento
console.log(`Probabilidade de cancelamento: ${(predResult * 100).toFixed(2)}%`)