#include <iostream>
#include <fstream>
#include <algorithm>
#include <iterator>
#include <ctime>
#include <limits>
#include "MLP.hpp"

using namespace std;

vector<vector<double>> lerMatrizTxt(ifstream& arq) {
    size_t linhas, colunas;
    arq >> linhas >> colunas;

    vector<vector<double>> matriz(linhas, vector<double>(colunas));

    for (size_t i = 0; i < linhas; i++) {
        for (size_t j = 0; j < colunas; j++) {
            arq >> matriz[i][j];
        }
    }

    return matriz;
}

bool carregarDataset(const string& caminho_entradas, const string& caminho_saidas,
                      vector<vector<double>>& entradas, vector<vector<double>>& saidas) {
    ifstream arquivo_entradas(caminho_entradas);
    ifstream arquivo_saidas(caminho_saidas);

    if (!arquivo_entradas.is_open() || !arquivo_saidas.is_open()) {
        cout << "Erro: nao foi possivel abrir os arquivos de entrada/saida.\n";
        return false;
    }

    entradas = lerMatrizTxt(arquivo_entradas);
    saidas   = lerMatrizTxt(arquivo_saidas);

    if (entradas.size() != saidas.size() || entradas.empty()) {
        cout << "Erro: os arquivos de entrada e saida sao incompativeis.\n";
        return false;
    }

    return true;
}

void treinar(MLP& rede, int iteracoes,
              const vector<vector<double>>& entradas,
              const vector<vector<double>>& saidas) {
    for (int epoca = 0; epoca < iteracoes; epoca++) {
        for (size_t i = 0; i < entradas.size(); i++) {
            vector<double> saida_real = rede.avaliar(entradas[i]);
            vector<double> erros(saida_real.size());

            for (size_t j = 0; j < saida_real.size(); j++) {
                erros[j] = saidas[i][j] - saida_real[j];
            }

            rede.backward(erros);
            rede.aplicar_gradientes();
        }

        if (iteracoes >= 10 && (epoca + 1) % (iteracoes / 10) == 0) {
            cout << "  Epoca " << (epoca + 1) << "/" << iteracoes << "\n";
        }
    }
}

double calcularErroMedio(MLP& rede,
                          const vector<vector<double>>& entradas,
                          const vector<vector<double>>& saidas) {
    double soma_erros = 0;

    for (size_t i = 0; i < entradas.size(); i++) {
        vector<double> saida_real = rede.avaliar(entradas[i]);
        for (size_t j = 0; j < saida_real.size(); j++) {
            double erro = saidas[i][j] - saida_real[j];
            soma_erros += erro * erro;
        }
    }

    return soma_erros / entradas.size();
}

void limparEntradaPadrao() {
    cin.clear();
    cin.ignore(numeric_limits<streamsize>::max(), '\n');
}

int lerInteiro(const string& mensagem, int minimo = 1) {
    int valor;
    while (true) {
        cout << mensagem;
        if (cin >> valor && valor >= minimo) break;
        cout << "Valor invalido. Tente novamente.\n";
        limparEntradaPadrao();
    }
    return valor;
}

vector<int> lerArquiteturaRede() {
    int camadas = lerInteiro("Quantidade de camadas (incluindo a de saida): ");

    cout << "Informe a quantidade de neuronios para cada uma das " << camadas << " camadas:\n";
    vector<int> neuronios_por_camada;
    neuronios_por_camada.reserve(camadas);

    for (int i = 0; i < camadas; i++) {
        string rotulo = (i == camadas - 1)
            ? "  Camada de saida: "
            : "  Camada oculta " + to_string(i + 1) + ": ";
        neuronios_por_camada.push_back(lerInteiro(rotulo));
    }

    return neuronios_por_camada;
}

MLP* criarRedeViaTreinamento(const vector<vector<double>>& entradas,
                              const vector<vector<double>>& saidas) {
    vector<int> arquitetura = lerArquiteturaRede();
    int epocas = lerInteiro("Numero de epocas de treinamento: ");

    MLP* rede = new MLP(arquitetura, (int)entradas[0].size());

    cout << "\nTreinando rede...\n";
    treinar(*rede, epocas, entradas, saidas);
    cout << "Treinamento concluido. Erro quadratico medio final: "
         << calcularErroMedio(*rede, entradas, saidas) << "\n\n";

    return rede;
}

MLP* carregarRedeDeArquivo() {
    string caminho;
    cout << "Caminho do arquivo da rede (.bin): ";
    cin >> caminho;

    MLP* rede = MLP::carregar(caminho);
    if (!rede) {
        cout << "Nao foi possivel carregar a rede a partir de \"" << caminho << "\".\n";
        return nullptr;
    }

    cout << "Rede carregada com sucesso a partir de \"" << caminho << "\".\n\n";
    return rede;
}

void mostrarSaidasDataset(MLP& rede, const vector<vector<double>>& entradas) {
    cout << "\n--- Saidas da rede para o dataset de treino ---\n";
    for (const auto& entrada : entradas) {
        for (double v : entrada) printf("%.2f ", v);

        vector<double> saida = rede.avaliar(entrada);
        printf("-> ");
        for (double v : saida) printf("%.4f ", v);
        printf("\n");
    }
    cout << "\n";
}

void avaliarEntradaManual(MLP& rede, size_t tamanho_entrada) {
    cout << "\nInforme " << tamanho_entrada << " valor(es) de entrada, separados por espaco:\n> ";

    vector<double> entrada;
    entrada.reserve(tamanho_entrada);
    copy_n(istream_iterator<double>(cin), tamanho_entrada, back_inserter(entrada));

    if (cin.fail()) {
        cout << "Entrada invalida.\n\n";
        limparEntradaPadrao();
        return;
    }

    vector<double> saida = rede.avaliar(entrada);

    cout << "Saida: ";
    for (double v : saida) printf("%.4f ", v);
    cout << "\n\n";
}

void salvarRedeEmArquivo(MLP& rede) {
    string caminho;
    cout << "Nome do arquivo para salvar (ex: rede.bin): ";
    cin >> caminho;

    rede.salvar(caminho);
    cout << "Rede salva em \"" << caminho << "\".\n\n";
}

void exibirMenu() {
    cout << "===== MLP - Menu =====\n"
         << "1. Avaliar dataset de treino\n"
         << "2. Avaliar uma nova entrada\n"
         << "3. Salvar rede em arquivo\n"
         << "4. Sair\n"
         << "Escolha uma opcao: ";
}

int main(int argc, char* argv[]) {
    std::srand((unsigned)std::time(nullptr));

    if (argc < 3) {
        cout << "Uso: " << argv[0] << " <entradas.in> <saidas.out>\n";
        return 1;
    }

    vector<vector<double>> entradas, saidas;
    if (!carregarDataset(argv[1], argv[2], entradas, saidas)) {
        return 1;
    }

    MLP* rede = nullptr;

    cout << "Deseja carregar uma rede ja treinada? (s/n): ";
    char resposta;
    cin >> resposta;

    if (resposta == 's' || resposta == 'S') {
        rede = carregarRedeDeArquivo();
    }

    if (!rede) {
        rede = criarRedeViaTreinamento(entradas, saidas);
    }

    bool executando = true;
    while (executando) {
        exibirMenu();

        int opcao;
        if (!(cin >> opcao)) {
            limparEntradaPadrao();
            continue;
        }

        switch (opcao) {
            case 1:
                mostrarSaidasDataset(*rede, entradas);
                break;
            case 2:
                avaliarEntradaManual(*rede, entradas[0].size());
                break;
            case 3:
                salvarRedeEmArquivo(*rede);
                break;
            case 4:
                executando = false;
                break;
            default:
                cout << "Opcao invalida.\n\n";
        }
    }

    delete rede;
    cout << "Encerrando.\n";
    return 0;
}
