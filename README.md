# flip2pdf

Ferramenta rápida, modular e pronta para agentes (**CLI + Servidor MCP**) para gerar **PDFs pesquisáveis de alta resolução** com texto selecionável alinhado por colunas.

## Recursos

- **Múltiplas fontes de entrada (`adapters/`):**
  - **AnyFlip CDN:** `https://anyflip.com/<user>/<book>/` (via `online.anyflip.com/.../config.js`, priorizando `/files/large/`).
  - **HTML salvo:** arquivo `.html` salvo pelo navegador (`Ctrl + S` -> *Página da Web, Completa*) com `config.js`.
  - **Captura `.har`:** arquivo `.har` exportado do DevTools (*Network -> Export HAR*) — funciona para quase qualquer leitor web sem código específico por site.
  - **Pasta de imagens:** `.webp`, `.jpg`, `.jpeg`, `.png` em ordem natural.
  - **PDF existente:** aplica OCR nativo alinhado em PDFs escaneados ou só-imagem.
- **OCR rápido em memória:** usa `Windows.Media.Ocr` (`pywinrt`) direto em buffers `RGBA8` no Windows (sem arquivos temporários nem subprocessos), com seleção de idioma (`--lang en-US`, recomendável instalar o pacote OCR em inglês no Windows via PowerShell admin: `Add-WindowsCapability -Online -Name 'Language.OCR~~~en-US~0.0.1.0'`) e opção `--ocr rapidocr` (modelo neural PP-OCRv4, mais preciso em scans ruidosos sem `bookText.xml`, porém mais lento em CPU) também usada como fallback em Linux/macOS.
- **Camada de texto estilo `OCRmyPDF`:** stream PDF único por página (`BT ... ET`) com baseline e fonte uniformes por linha e escala horizontal (`Tz`) exata palavra por palavra, garantindo seleção contínua sem pular palavras; quando o CDN expõe `bookText.xml`, corrige automaticamente pequenos erros de OCR mantendo as coordenadas exatas (desative com `--no-reference-text`).
- **Ordenação inteligente por colunas (*XY-Cut* recursivo):** mantém títulos largos no topo e lê coluna esquerda antes da direita.
- **Verificação de qualidade (`verify`):** checa resolução mínima/média, contagem de páginas, cobertura de texto selecionável e amostra extraída.
- **Servidor MCP (`flip2pdf-mcp`):** pronto para uso por agentes autônomos.

---

## Instalação

```bash
git clone https://github.com/andre12burger/flip2pdf.git
cd flip2pdf
pip install -e .
```

Para incluir o fallback multiplataforma (`rapidocr-onnxruntime`, recomendado no Linux):

```bash
pip install -e ".[ocr-fallback]"
```

---

## Uso (CLI)

### 1. Inspecionar uma fonte antes de baixar
```bash
flip2pdf inspect "https://anyflip.com/lwrj/tdos/"
```

### 2. Gerar PDF pesquisável em alta resolução
```bash
# Direto da URL (quando o CDN é público)
flip2pdf "https://anyflip.com/lwrj/tdos/" -o "Hoard_of_the_Dragon_Queen.pdf"

# A partir de um .har exportado do navegador (cobre sites com login/Cloudflare)
flip2pdf "captura.har" -o "livro.pdf"

# A partir de HTML salvo ou pasta de imagens
flip2pdf "pagina_salva.html" -o "livro.pdf"
flip2pdf "./paginas/" -o "livro.pdf"
```

### 3. Testar qualidade de um PDF gerado
```bash
flip2pdf verify "Hoard_of_the_Dragon_Queen.pdf"
```

---

## Uso como Servidor MCP (Agentes Autônomos)

Inicie manualmente com `flip2pdf-mcp`, ou adicione na configuração MCP do seu cliente (Antigravity, Claude Desktop, Cursor):

```json
{
  "mcpServers": {
    "flip2pdf": {
      "command": "flip2pdf-mcp"
    }
  }
}
```

### Tools MCP expostas

| Tool | Descrição |
| :--- | :--- |
| `inspect_source` | Detecta o adaptador, título e quantidade de páginas de uma URL, `.har`, `.html`, `.pdf` ou pasta. |
| `build_searchable_pdf` | Baixa/carrega páginas em paralelo, executa OCR + XY-Cut e gera o PDF pesquisável. |
| `ocr_existing_pdf` | Aplica OCR alinhado por colunas em um PDF escaneado/só-imagem existente. |
| `verify_pdf_quality` | Audita integridade, resolução das imagens e cobertura de texto selecionável do PDF. |

---

## Aplicabilidade e Limites

- **Funciona direto por URL:** leitores cujos assets de página estão em CDNs públicos (ex.: `online.anyflip.com`).
- **Funciona via `.har` ou HTML salvo:** sites protegidos por sessão/login/WAF onde o usuário acessa legitimamente pelo navegador.
- **Fora de escopo:** não realiza *bypass* de CAPTCHAs, desafios anti-bot ou DRM criptografado.

## Desenvolvimento e Testes

```bash
pip install -e ".[dev]"
pytest -v
```
