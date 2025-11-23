import streamlit as st
from ase import Atoms, Atom
from ase.calculators.emt import EMT
from ase.calculators.lj import LennardJones
from ase.build import molecule
from ase.io import write
from ase.data import chemical_symbols, atomic_names, atomic_numbers, atomic_masses
import numpy as np
import tempfile
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import streamlit.components.v1 as components

# Page config
st.set_page_config(
    page_title="Quantum Energy Estimator Pro",
    page_icon="⚛️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main {background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);}
    .stAlert {border-radius: 10px;}
    div[data-testid="stMetricValue"] {font-size: 2rem; font-weight: bold;}
    h1 {
        background: linear-gradient(135deg, #60a5fa 0%, #a78bfa 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3rem;
        text-align: center;
        padding: 1rem;
    }
    .stat-card {
        background: #1e293b;
        padding: 20px;
        border-radius: 10px;
        border-left: 4px solid #2563eb;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

# Molecule dictionary
DIATOMIC_ELEMENTS = {
    "H": "Hydrogen", "N": "Nitrogen", "O": "Oxygen", "F": "Fluorine",
    "Cl": "Chlorine", "Br": "Bromine", "I": "Iodine", "S": "Sulfur"
}

MOLECULES = {}
for symbol, name in DIATOMIC_ELEMENTS.items():
    formula = f"{symbol}2"
    MOLECULES[formula] = {"name": f"{name} (diatomic)", "bond": f"{symbol}-{symbol}"}

MOLECULES.update({
    "HF": {"name": "Hydrogen Fluoride", "bond": "H-F"},
    "HCl": {"name": "Hydrogen Chloride", "bond": "H-Cl"},
    "H2O": {"name": "Water", "bond": "O-H"},
    "CO2": {"name": "Carbon Dioxide", "bond": "C=O"},
    "CO": {"name": "Carbon Monoxide", "bond": "C≡O"},
    "NH3": {"name": "Ammonia", "bond": "N-H"},
    "SO2": {"name": "Sulfur Dioxide", "bond": "S=O"},
    "NO2": {"name": "Nitrogen Dioxide", "bond": "N=O"},
    "CH4": {"name": "Methane", "bond": "C-H"},
    "C2H6": {"name": "Ethane", "bond": "C-C / C-H"},
    "C2H4": {"name": "Ethene", "bond": "C=C / C-H"},
    "C6H6": {"name": "Benzene", "bond": "C=C / C-H"},
    "CH3OH": {"name": "Methanol", "bond": "C-O / O-H"},
})

# Custom molecule builders
custom_molecules = {
    "Br2": Atoms("Br2", positions=[(0, 0, 0), (2.5, 0, 0)]),
    "I2": Atoms("I2", positions=[(0, 0, 0), (2.7, 0, 0)]),
    "NaCl": Atoms([Atom("Na", (0, 0, 0)), Atom("Cl", (2.36, 0, 0))]),
    "KCl": Atoms([Atom("K", (0, 0, 0)), Atom("Cl", (2.67, 0, 0))]),
}

def build_custom_molecule(formula):
    return custom_molecules.get(formula, None)

def get_calculator(symbols):
    supported_emts = {"Al", "Ni", "Cu", "Pt", "Ag", "Au"}
    if set(symbols).issubset(supported_emts):
        return EMT()
    return LennardJones(sigma=2.0, epsilon=0.1)

def compute_energy(input_name: str):
    input_name = input_name.strip()
    
    # Check if predefined molecule
    if input_name in MOLECULES:
        try:
            mol = molecule(input_name)
        except Exception:
            mol = build_custom_molecule(input_name)
        
        if mol is None:
            raise ValueError(f"No builder available for {input_name}")
        
        mol.calc = get_calculator(mol.get_chemical_symbols())
        return {
            "type": "Molecule",
            "formula": input_name,
            "name": MOLECULES[input_name]["name"],
            "bond": MOLECULES[input_name]["bond"],
            "energy": mol.get_potential_energy(),
            "calculator": type(mol.calc).__name__,
            "atoms": mol,
        }
    
    # Try ASE molecule builder
    try:
        mol = molecule(input_name)
        mol.calc = get_calculator(mol.get_chemical_symbols())
        return {
            "type": "Molecule",
            "formula": input_name,
            "name": input_name,
            "bond": "Unknown",
            "energy": mol.get_potential_energy(),
            "calculator": type(mol.calc).__name__,
            "atoms": mol,
        }
    except Exception as e:
        raise ValueError(f"{input_name} not recognized as a molecule: {str(e)}")

def create_3dmol_html(xyz_content, width=700, height=500):
    """Create HTML with 3Dmol.js visualization"""
    xyz_escaped = xyz_content.replace('`', '\\`').replace('$', '\\$')
    
    html = f"""
    <div id="container-01" style="width: {width}px; height: {height}px; position: relative; background: #000; border-radius: 8px;"></div>
    <script src="https://3Dmol.csb.pitt.edu/build/3Dmol-min.js"></script>
    <script>
        let element = document.getElementById('container-01');
        let config = {{ backgroundColor: 'black' }};
        let viewer = window.$3Dmol.createViewer(element, config);
        
        let xyzData = `{xyz_escaped}`;
        viewer.addModel(xyzData, "xyz");
        viewer.setStyle({{}}, {{stick: {{radius: 0.2}}, sphere: {{scale: 0.3}}}});
        viewer.zoomTo();
        viewer.render();
        viewer.spin(true);
    </script>
    """
    return html

# Initialize session state
if 'history' not in st.session_state:
    st.session_state.history = []
if 'current_result' not in st.session_state:
    st.session_state.current_result = None

# Header
st.markdown("<h1>⚛️ Quantum Energy Estimator Pro</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #94a3b8; font-size: 1.1rem;'>Advanced molecular energy calculations with ASE, EMT & Lennard-Jones potentials</p>", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.header("🎛️ Input Selection")
    
    input_mode = st.radio(
        "Input Type",
        ["Molecule", "Custom Formula"],
        help="Choose the type of calculation"
    )
    
    query = None
    
    if input_mode == "Molecule":
        mol_options = [f"{f} - {MOLECULES[f]['name']}" for f in MOLECULES]
        mol_choice = st.selectbox("Select Molecule", mol_options)
        query = mol_choice.split()[0]
        
        st.info(f"""
        **Molecule Properties:**
        - Formula: {query}
        - Name: {MOLECULES[query]['name']}
        - Bond Type: {MOLECULES[query]['bond']}
        """)
        
    else:
        query = st.text_input(
            "Enter Chemical Formula",
            placeholder="e.g., C3H8, NH3, SO2",
            help="Enter a valid chemical formula"
        )
        if query:
            st.warning("⚠️ Custom formula - will use ASE builder if available")
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    with col1:
        compute_btn = st.button("🔬 Compute", use_container_width=True, type="primary")
    with col2:
        compare_btn = st.button("📊 Compare", use_container_width=True)
    
    if st.button("🗑️ Clear History", use_container_width=True):
        st.session_state.history = []
        st.success("History cleared!")
        st.rerun()

# Main computation
if compute_btn and query:
    with st.spinner("🔄 Computing energy levels..."):
        try:
            result = compute_energy(query)
            st.session_state.current_result = result
            
            # Add to history
            result['timestamp'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            st.session_state.history.insert(0, result)
            if len(st.session_state.history) > 10:
                st.session_state.history.pop()
            
            st.success("✅ Calculation completed successfully!")
            
        except Exception as e:
            st.error(f"❌ Error: {str(e)}")
            st.session_state.current_result = None

# Display results
if st.session_state.current_result:
    result = st.session_state.current_result
    
    # Tabs
    tab1, tab2, tab3, tab4 = st.tabs(["📋 Overview", "🔮 3D Structure", "📊 Analysis", "🕐 History"])
    
    with tab1:
        st.subheader("Calculation Results")
        
        # Metrics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Formula", result['formula'])
        with col2:
            st.metric("Energy", f"{result['energy']:.4f} eV")
        with col3:
            st.metric("Calculator", result['calculator'])
        with col4:
            st.metric("Type", result['type'])
        
        # Properties
        st.markdown("### Molecular Properties")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown(f"""
            <div class="stat-card">
                <div style="font-size: 2rem;">🧪</div>
                <div style="color: #94a3b8; font-size: 0.9rem;">Name</div>
                <div style="font-size: 1.2rem; font-weight: 600;">{result['name']}</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            weight = result['atoms'].get_masses().sum()
            st.markdown(f"""
            <div class="stat-card">
                <div style="font-size: 2rem;">⚖️</div>
                <div style="color: #94a3b8; font-size: 0.9rem;">Molecular Weight</div>
                <div style="font-size: 1.2rem; font-weight: 600;">{weight:.3f} u</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown(f"""
            <div class="stat-card">
                <div style="font-size: 2rem;">🔗</div>
                <div style="color: #94a3b8; font-size: 0.9rem;">Bond Type</div>
                <div style="font-size: 1.2rem; font-weight: 600;">{result['bond']}</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            atom_count = len(result['atoms'])
            st.markdown(f"""
            <div class="stat-card">
                <div style="font-size: 2rem;">⚛️</div>
                <div style="color: #94a3b8; font-size: 0.9rem;">Atom Count</div>
                <div style="font-size: 1.2rem; font-weight: 600;">{atom_count}</div>
            </div>
            """, unsafe_allow_html=True)
        
        # Detailed info
        st.markdown("### Detailed Information")
        info_df = pd.DataFrame({
            'Property': ['Formula', 'Name', 'Type', 'Energy', 'Calculator', 'Atoms', 'Mass'],
            'Value': [
                result['formula'],
                result['name'],
                result['type'],
                f"{result['energy']:.6f} eV",
                result['calculator'],
                len(result['atoms']),
                f"{result['atoms'].get_masses().sum():.3f} u"
            ]
        })
        st.dataframe(info_df, use_container_width=True, hide_index=True)
    
    with tab2:
        st.subheader("3D Molecular Structure")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # Generate XYZ content
            with tempfile.NamedTemporaryFile(suffix=".xyz", delete=False, mode='w') as tmp:
                write(tmp.name, result['atoms'], format="xyz")
                with open(tmp.name, 'r') as f:
                    xyz_content = f.read()
            
            # Display 3D structure
            html_code = create_3dmol_html(xyz_content, width=700, height=500)
            components.html(html_code, height=520)
        
        with col2:
            st.markdown("### Controls & Info")
            st.info(f"""
            **Molecule:** {result['formula']}
            
            **Atoms:** {len(result['atoms'])}
            
            **Elements:** {', '.join(set(result['atoms'].get_chemical_symbols()))}
            
            **Visualization:**
            - 🔄 Auto-rotating
            - 🖱️ Mouse: Rotate view
            - 🔍 Scroll: Zoom in/out
            """)
            
            # Download XYZ
            st.download_button(
                label="💾 Download XYZ File",
                data=xyz_content,
                file_name=f"{result['formula']}.xyz",
                mime="chemical/x-xyz",
                use_container_width=True
            )
            
            # Atom positions
            with st.expander("📍 Atomic Positions"):
                positions_df = pd.DataFrame(
                    result['atoms'].get_positions(),
                    columns=['X (Å)', 'Y (Å)', 'Z (Å)']
                )
                positions_df.insert(0, 'Atom', result['atoms'].get_chemical_symbols())
                st.dataframe(positions_df, use_container_width=True)
    
    with tab3:
        st.subheader("Energy Analysis & Comparison")
        
        # Comparison with common molecules
        comparison_molecules = ['H2', 'O2', 'N2', 'CO2', 'CH4', 'H2O']
        comparison_data = []
        
        for mol_formula in comparison_molecules:
            try:
                comp_result = compute_energy(mol_formula)
                comparison_data.append({
                    'Molecule': mol_formula,
                    'Energy (eV)': comp_result['energy'],
                    'Type': 'Reference'
                })
            except:
                pass
        
        # Add current molecule
        comparison_data.append({
            'Molecule': result['formula'],
            'Energy (eV)': result['energy'],
            'Type': 'Current'
        })
        
        df_comp = pd.DataFrame(comparison_data)
        
        # Bar chart
        fig = px.bar(
            df_comp,
            x='Molecule',
            y='Energy (eV)',
            color='Type',
            title='Energy Comparison',
            color_discrete_map={'Reference': '#60a5fa', 'Current': '#a78bfa'}
        )
        fig.update_layout(
            plot_bgcolor='rgba(15, 23, 42, 0.8)',
            paper_bgcolor='rgba(30, 41, 59, 0.8)',
            font_color='#f1f5f9',
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Energy distribution
        if len(st.session_state.history) > 1:
            st.markdown("### Historical Energy Trends")
            hist_df = pd.DataFrame([
                {'Formula': h['formula'], 'Energy': h['energy'], 'Time': h['timestamp']}
                for h in st.session_state.history
            ])
            
            fig2 = px.line(
                hist_df,
                x='Time',
                y='Energy',
                markers=True,
                title='Energy Over Calculations'
            )
            fig2.update_layout(
                plot_bgcolor='rgba(15, 23, 42, 0.8)',
                paper_bgcolor='rgba(30, 41, 59, 0.8)',
                font_color='#f1f5f9'
            )
            st.plotly_chart(fig2, use_container_width=True)
    
    with tab4:
        st.subheader("Calculation History")
        
        if st.session_state.history:
            for idx, hist_item in enumerate(st.session_state.history):
                with st.expander(f"#{idx+1} - {hist_item['formula']} ({hist_item['timestamp']})"):
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Energy", f"{hist_item['energy']:.4f} eV")
                    with col2:
                        st.metric("Calculator", hist_item['calculator'])
                    with col3:
                        st.metric("Type", hist_item['type'])
                    
                    if st.button(f"🔄 Reload", key=f"reload_{idx}"):
                        st.session_state.current_result = hist_item
                        st.rerun()
        else:
            st.info("No calculations yet. Start computing to build history!")

else:
    st.info("👈 Select a molecule or enter a custom formula in the sidebar, then click **Compute** to begin!")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #94a3b8; padding: 20px;'>
    <p>⚛️ <strong>Quantum Energy Estimator Pro</strong> | Built with ASE, 3Dmol.js, Plotly & Streamlit</p>
    <p style='font-size: 0.9rem;'>Enhanced molecular visualization • Real-time calculations • Interactive 3D structures</p>
</div>
""", unsafe_allow_html=True)
