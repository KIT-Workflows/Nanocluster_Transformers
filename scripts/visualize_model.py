import tensorflow as tf
from engine.modeling.ft_transformer import FeatureTokenizerTransformer
import argparse
from typing import Optional
import os


def generate_mermaid_graph(model: FeatureTokenizerTransformer) -> str:
    """
    Generates a Mermaid graph definition for the model architecture.

    Args:
        model (FeatureTokenizerTransformer): The model to visualize.

    Returns:
        str: A string containing the Mermaid graph definition.
    """
    lines = []
    lines.append("graph TD;")
    
    # --- Inputs ---
    lines.append('    subgraph Inputs')
    lines.append('        A[Categorical Inputs];')
    lines.append('        B[Continuous Inputs];')
    lines.append('    end')
    lines.append("")

    # --- Feature Tokenizer ---
    tokenizer = model.tokenizer
    lines.append(f'    subgraph {tokenizer.name} [Feature Tokenizer]')
    lines.append('        C{Categorical Embeddings};')
    lines.append('        D[Continuous Projections];')
    lines.append('        E[Concat];')
    lines.append('        F[Dropout];')
    lines.append('    end')
    lines.append("")

    lines.append('    A --> C;')
    lines.append('    B --> D;')
    lines.append('    C --> E;')
    lines.append('    D --> E;')
    lines.append('    E --> F;')
    lines.append("")

    # --- Transformer Blocks ---
    last_node = 'F'
    for i, block in enumerate(model.transformer_blocks):
        block_id = i + 1
        lines.append(f'    subgraph {block.name} [Transformer Block {block_id}]')
        
        # Attention part
        lines.append(f'        ATT_{i}[Multi-Head Attention];')
        lines.append(f'        DROP1_{i}[Dropout];')
        lines.append(f'        ADD1_{i}[Add];')
        lines.append(f'        NORM1_{i}[Layer Norm];')
        
        # FFN part
        lines.append(f'        subgraph FFN_{i} [Feed-Forward Network]')
        lines.append(f'            DENSE1_{i}[Dense];')
        lines.append(f'            DENSE2_{i}[Dense];')
        lines.append('        end')
        lines.append(f'        DROP2_{i}[Dropout];')
        lines.append(f'        ADD2_{i}[Add];')
        lines.append(f'        NORM2_{i}[Layer Norm];')
        lines.append('    end')
        lines.append("")
        
        # Connections for Attention part
        lines.append(f'    {last_node} --> ATT_{i};')
        lines.append(f'    ATT_{i} --> DROP1_{i};')
        lines.append(f'    DROP1_{i} --> ADD1_{i};')
        lines.append(f'    {last_node} --> ADD1_{i};')
        lines.append(f'    ADD1_{i} --> NORM1_{i};')
        
        # Connections for FFN part
        lines.append(f'    NORM1_{i} --> DENSE1_{i};')
        lines.append(f'    DENSE1_{i} --> DENSE2_{i};')
        lines.append(f'    DENSE2_{i} --> DROP2_{i};')
        lines.append(f'    DROP2_{i} --> ADD2_{i};')
        lines.append(f'    NORM1_{i} --> ADD2_{i};')
        lines.append(f'    ADD2_{i} --> NORM2_{i};')
        lines.append("")

        last_node = f'NORM2_{i}'

    # --- MLP Head ---
    lines.append('    subgraph "MLP Head"')
    lines.append(f'        G["{model.flatten.name} (Flatten)"];')
    
    prev_mlp_node = 'G'
    for i, layer in enumerate(model.mlp_layers):
        mlp_node_id = f'MLP_{i}'
        lines.append(f'        {mlp_node_id}["{layer.name} ({layer.__class__.__name__})"];')
        lines.append(f'        {prev_mlp_node} --> {mlp_node_id};')
        prev_mlp_node = mlp_node_id

    lines.append(f'        H["{model.output_layer.name} (Dense, Output)"];')
    lines.append(f'        {prev_mlp_node} --> H;')
    lines.append('    end')
    lines.append("")
    
    lines.append(f'    {last_node} --> G;')

    return "\n".join(lines) + "\n"


def visualize_model(model_path: str, mermaid: bool = False, output_file: Optional[str] = None):
    """
    Loads a FeatureTokenizerTransformer model and prints its summary or Mermaid graph.

    Args:
        model_path (str): The path to the saved model directory.
        mermaid (bool): If True, prints the Mermaid graph instead of the summary.
        output_file (Optional[str]): Path to save the Mermaid graph.
    """
    print(f"Loading model from: {model_path}")
    
    # Load the model from the specified path
    model = FeatureTokenizerTransformer.load_from_saved(model_path)
    
    if mermaid:
        mermaid_code = generate_mermaid_graph(model)
        
        if output_file:
            out_dir = os.path.dirname(output_file)
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            with open(output_file, "w", encoding="utf-8") as f:
                f.write("```mermaid\n")
                f.write(mermaid_code)
                f.write("```\n")
            print(f"Mermaid graph saved to: {output_file}")
        else:
            print("```mermaid")
            print(mermaid_code, end="")
            print("```")
    else:
        # Print the model summary
        print("Model Summary:")
        model.summary()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize FeatureTokenizerTransformer model.")
    parser.add_argument(
        "--model-path", 
        type=str, 
        default="intnano-artifacts/20251005_154144/finetuned_model",
        help="Path to the saved model directory."
    )
    parser.add_argument(
        "--mermaid",
        action="store_true",
        help="Generate a Mermaid graph definition of the model."
    )
    parser.add_argument(
        "--output",
        type=str,
        default="analysis_output/model_architecture.md",
        help="Output file for the Mermaid graph. If not provided, prints to terminal."
    )
    args = parser.parse_args()
    
    # Visualize the model
    visualize_model(args.model_path, mermaid=args.mermaid, output_file=args.output if args.mermaid else None)
