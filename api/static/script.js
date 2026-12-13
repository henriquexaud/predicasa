// Front-end do PrediCasa: envia o formulário para a API e mostra o resultado.

const NOMES_FAIXAS = { economico: "Econômico", medio: "Médio", alto: "Alto" };
const ORDEM_FAIXAS = ["economico", "medio", "alto"];

const EXEMPLO = {
  cidade: "São Paulo",
  area: 70,
  quartos: 2,
  banheiros: 2,
  vagas: 1,
  andar: 8,
  condominio: 900,
  iptu: 150,
  pet: true,
  mobiliado: false,
};

const formulario = document.getElementById("formulario");
const caixaErro = document.getElementById("erro");

function formatarReais(valor) {
  return valor.toLocaleString("pt-BR", { style: "currency", currency: "BRL", maximumFractionDigits: 0 });
}

function descreverIntervalo({ min, max }) {
  if (min === null) return `Aluguel de até ${formatarReais(max)}`;
  if (max === null) return `Aluguel acima de ${formatarReais(min)}`;
  return `Aluguel acima de ${formatarReais(min)} até ${formatarReais(max)}`;
}

function lerFormulario() {
  const dados = new FormData(formulario);
  const imovel = { cidade: dados.get("cidade") };
  for (const campo of ["area", "quartos", "banheiros", "vagas", "andar", "condominio", "iptu"]) {
    const valor = dados.get(campo);
    imovel[campo] = valor === "" ? null : Number(valor);
  }
  imovel.pet = formulario.elements.pet.checked ? 1 : 0;
  imovel.mobiliado = formulario.elements.mobiliado.checked ? 1 : 0;
  return imovel;
}

function preencherExemplo() {
  for (const [campo, valor] of Object.entries(EXEMPLO)) {
    const elemento = formulario.elements[campo];
    if (elemento.type === "checkbox") elemento.checked = valor;
    else elemento.value = valor;
  }
  mostrarErro("");
}

function mostrarErro(mensagem) {
  caixaErro.textContent = mensagem;
  caixaErro.hidden = !mensagem;
}

function criarBarra(faixa, probabilidade) {
  const percentual = Math.round(probabilidade * 100);
  const barra = document.createElement("div");
  barra.className = "barra";

  const rotulo = document.createElement("div");
  rotulo.className = "barra-rotulo";
  const nome = document.createElement("span");
  nome.textContent = NOMES_FAIXAS[faixa];
  const valor = document.createElement("span");
  valor.textContent = `${percentual}%`;
  rotulo.append(nome, valor);

  const trilho = document.createElement("div");
  trilho.className = "barra-trilho";
  const preenchida = document.createElement("div");
  preenchida.className = `barra-preenchida ${faixa}`;
  preenchida.style.width = `${percentual}%`;
  trilho.append(preenchida);

  barra.append(rotulo, trilho);
  return barra;
}

function mostrarResultado(resultado) {
  const selo = document.getElementById("selo");
  selo.textContent = NOMES_FAIXAS[resultado.faixa];
  selo.className = `selo ${resultado.faixa}`;
  document.getElementById("intervalo").textContent = descreverIntervalo(resultado.intervalo);

  const barras = document.getElementById("barras");
  barras.replaceChildren(
    ...ORDEM_FAIXAS.map((faixa) => criarBarra(faixa, resultado.probabilidades[faixa] ?? 0))
  );

  document.getElementById("vazio").hidden = true;
  document.getElementById("previsao").hidden = false;
}

async function classificar(evento) {
  evento.preventDefault();
  mostrarErro("");
  const botao = formulario.querySelector("button[type=submit]");
  botao.disabled = true;
  botao.textContent = "Classificando...";

  try {
    const resposta = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(lerFormulario()),
    });
    const corpo = await resposta.json();
    if (!resposta.ok) {
      mostrarErro(corpo.erro || "Não foi possível classificar o imóvel.");
      return;
    }
    mostrarResultado(corpo);
  } catch (erro) {
    mostrarErro("Não foi possível falar com o servidor. Ele está rodando?");
  } finally {
    botao.disabled = false;
    botao.textContent = "Classificar";
  }
}

async function carregarInfoModelo() {
  try {
    const resposta = await fetch("/api/health");
    const info = await resposta.json();
    const acuracia = Math.round(info.metricas_teste.acuracia * 100);
    document.getElementById("info-modelo").textContent =
      `Modelo: ${info.algoritmo} · acurácia de ${acuracia}% no conjunto de teste`;
  } catch (erro) {
    // A informação do modelo é opcional; a página funciona sem ela.
  }
}

formulario.addEventListener("submit", classificar);
document.getElementById("exemplo").addEventListener("click", preencherExemplo);
carregarInfoModelo();
