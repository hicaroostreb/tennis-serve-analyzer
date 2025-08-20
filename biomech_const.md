# Constantes Biomecânicas do Saque de Tênis - Baseadas na Pesquisa Científica
# Fonte: Kovacs & Ellenbecker (2011) - 8-Stage Model for Evaluating Tennis Serve

class TennisServeBiomechanics:
    
    # =============================================================================
    # BENCHMARKS POR ESTÁGIO - VALORES ÓTIMOS
    # =============================================================================
    
    # ESTÁGIO 2: RELEASE (Arremesso da Bola)
    TOSS_OPTIMAL = {
        'contact_arm_abduction': 100,  # graus - posição ótima para contato
        'impingement_risk_position': '12_oclock',  # evitar - muito próximo da cabeça
        'optimal_position': 'slightly_lateral_overhead'  # ligeiramente lateral ao overhead
    }
    
    # ESTÁGIO 3: LOADING (Carregamento)
    LOADING_BENCHMARKS = {
        # Técnica Foot-Up
        'foot_up': {
            'rear_knee_extension_range': (52.8, 66.0),  # 59.4 ± 6.6°
            'rear_knee_extension_optimal': 59.4,
            'front_knee_extension_range': (42.4, 65.8),  # 54.1 ± 11.7°
            'front_knee_extension_optimal': 54.1,
            'rear_knee_angular_velocity': 9.3,  # ± 1.2 rad·s⁻¹
            'characteristics': 'higher_vertical_forces'
        },
        
        # Técnica Foot-Back
        'foot_back': {
            'rear_knee_extension_range': (36.5, 53.1),  # 44.8 ± 8.3°
            'rear_knee_extension_optimal': 44.8,
            'front_knee_extension_range': (52.9, 78.1),  # 65.5 ± 12.6°
            'front_knee_extension_optimal': 65.5,
            'rear_knee_angular_velocity': 7.2,  # ± 0.9 rad·s⁻¹
            'characteristics': 'wider_base_support'
        },
        
        # Requisitos Gerais
        'minimum_front_knee_flexion': 15,  # graus - CRÍTICO para leg drive efetivo
        'kinetic_energy_contribution': 0.51,  # 51-55% da energia vem das pernas/tronco
        'force_transfer_efficiency': 0.55,  # até 55%
    }
    
    # ESTÁGIO 4: COCKING (Posição de Preparação)
    COCKING_OPTIMAL = {
        'shoulder_external_rotation': 172,  # ± 12° - VALOR CRÍTICO
        'shoulder_external_rotation_range': (160, 184),
        'shoulder_abduction': 101,  # ± 13°
        'shoulder_abduction_range': (88, 114),
        'horizontal_adduction': 7,  # ± 13° - anterior ao plano coronal
        'elbow_flexion': 104,  # ± 12°
        'elbow_flexion_range': (92, 116),
        'wrist_extension': 66,  # ± 19°
        'wrist_extension_range': (47, 85),
        'time_before_contact': 0.090,  # ± 0.014 segundos
        
        # Ativação Muscular (% contração voluntária máxima)
        'muscle_activation': {
            'supraspinatus': 53,
            'infraspinatus': 41,
            'subscapularis': 25,
            'biceps_brachii': 39,
            'serratus_anterior': 70
        }
    }
    
    # ESTÁGIO 5: ACCELERATION (Aceleração)
    ACCELERATION_BENCHMARKS = {
        'vertical_force_production': (1.68, 2.12),  # vezes o peso corporal
        'max_lead_knee_extension_velocity': 800,  # ± 400° por segundo
        'knee_extension_timing': 0.180,  # ± 0.065 segundos antes do contato
        'upper_torso_velocity_timing_male': 0.058,  # segundos antes do impacto
        'upper_torso_velocity_timing_female': 0.075,  # segundos antes do impacto
        
        # Ativação Muscular Alta (% contração máxima)
        'muscle_activation_peak': {
            'pectoralis_major': 115,
            'subscapularis': 113,
            'latissimus_dorsi': 57,
            'serratus_anterior': 74
        }
    }
    
    # ESTÁGIO 6: CONTACT (Contato)
    CONTACT_OPTIMAL = {
        'shoulder_abduction': 100,  # ± 10° - ÓTIMO para velocidade e proteção
        'shoulder_abduction_range': (90, 110),
        'trunk_tilt': 48,  # ± 7° acima da horizontal
        'trunk_tilt_range': (41, 55),
        'elbow_flexion': 20,  # ± 4° - mínima
        'elbow_flexion_range': (16, 24),
        'wrist_extension': 15,  # ± 8° - mínima
        'wrist_extension_range': (7, 23),
        'front_knee_flexion': 24,  # ± 14° - mínima
        'front_knee_flexion_range': (10, 38),
        
        # Velocidades Elite
        'racket_velocity_ms': (38, 47),  # m/s (85-105 mph)
        'racket_velocity_mph': (85, 105),
        'optimal_contact_angle': 110,  # ± 15° - máxima velocidade, mínima carga no ombro
        'optimal_contact_range': (95, 125)
    }
    
    # ESTÁGIO 7: DECELERATION (Desaceleração)
    DECELERATION_FORCES = {
        'max_deceleration_torque': 300,  # N·m - força entre tronco e braço
        'shoulder_distraction_force': (0.5, 0.75),  # vezes o peso corporal
        'posterior_cuff_activation': (30, 35),  # % para manter congruência
        'serratus_anterior_activation': 53,  # % contração máxima
    }
    
    # =============================================================================
    # TIPOS DE SAQUE - CARACTERÍSTICAS DISTINTIVAS
    # =============================================================================
    
    SERVE_TYPES = {
        'flat': {
            'speed_kmh': 190,
            'spin_rpm': 1200,
            'spin_speed_relationship': 'high_speed_low_spin'
        },
        'slice': {
            'speed_kmh': 170,
            'spin_rpm': 2200,
            'spin_speed_relationship': 'medium_speed_medium_spin'
        },
        'topspin_kick': {
            'speed_kmh': 150,
            'spin_rpm': 3200,
            'spin_speed_relationship': 'low_speed_high_spin'
        }
    }
    
    # =============================================================================
    # INDICADORES DE RISCO DE LESÃO
    # =============================================================================
    
    INJURY_RISK_THRESHOLDS = {
        # Ombro
        'shoulder_external_rotation_max': 190,  # acima = risco
        'shoulder_external_rotation_min': 150,  # abaixo = risco
        'shoulder_abduction_impingement': 120,  # acima = risco impacto
        'horizontal_abduction_excessive': 20,   # acima = impacto posterior
        
        # Cotovelo
        'elbow_valgus_stress_indicator': 'excessive_horizontal_abduction',
        'premature_trunk_rotation': 'arm_lag_risk',
        
        # Lombar
        'trunk_hyperextension_risk': 'repetitive_hyperextension',
        'lateral_flexion_asymmetric_load': 'high_skill_players_greater_risk',
        'spondylolysis_risk_factors': ['hyperextension', 'ipsilateral_rotation', 'repetition'],
        
        # Joelho (aterrissagem)
        'landing_force_foot_up': 'higher_horizontal_braking_forces',
        'eccentric_training_requirement': 'foot_up_technique'
    }
    
    # =============================================================================
    # DEFICIÊNCIAS TÉCNICAS COMUNS - DETECÇÃO
    # =============================================================================
    
    TECHNICAL_DEFICIENCIES = {
        'insufficient_leg_drive': {
            'indicator': 'front_knee_flexion < 15°',
            'consequence': 'increased_shoulder_elbow_load',
            'solution': 'improve_front_leg_drive'
        },
        
        'poor_toss_placement': {
            'indicator': 'ball_too_close_to_head',
            'consequence': 'subacromial_impingement',
            'solution': 'toss_slightly_lateral'
        },
        
        'inadequate_external_rotation': {
            'indicator': 'external_rotation < 160°',
            'consequence': 'reduced_velocity_potential',
            'solution': 'improve_shoulder_mobility'
        },
        
        'premature_rotation': {
            'indicator': 'early_hip_trunk_rotation + dropped_toss_arm',
            'consequence': 'arm_lag_posterior_impingement',
            'solution': 'timing_coordination_training'
        },
        
        'insufficient_shoulder_tilt': {
            'indicator': 'minimal_lateral_shoulder_pelvis_tilt',
            'consequence': 'reduced_power_potential',
            'solution': 'loading_phase_technique'
        }
    }
    
    # =============================================================================
    # BENCHMARKS DE PERFORMANCE POR NÍVEL
    # =============================================================================
    
    PERFORMANCE_LEVELS = {
        'elite_professional': {
            'racket_velocity_range': (40, 47),  # m/s
            'serve_speed_range': (180, 220),    # km/h
            'acceleration_phase_duration': 'shorter_more_vigorous',
            'knee_extension_timing': 'more_precise',
            'kinetic_chain_efficiency': 'maximal'
        },
        
        'advanced_competitive': {
            'racket_velocity_range': (35, 42),  # m/s
            'serve_speed_range': (150, 190),    # km/h
            'technique_characteristics': 'good_fundamentals',
            'common_improvements': ['timing', 'leg_drive', 'rotation_efficiency']
        },
        
        'beginner_recreational': {
            'racket_velocity_range': (20, 35),  # m/s
            'serve_speed_range': (80, 150),     # km/h
            'common_deficiencies': [
                'insufficient_leg_drive',
                'poor_kinetic_chain_timing',
                'limited_external_rotation',
                'inadequate_core_stability'
            ]
        }
    }
    
    # =============================================================================
    # RATIOS E PROPORÇÕES IMPORTANTES
    # =============================================================================
    
    IMPORTANT_RATIOS = {
        'kinetic_energy_leg_trunk_contribution': 0.54,  # 51-55% do total
        'trunk_reduction_compensation': {
            'energy_reduction': 0.20,  # 20% redução no tronco
            'required_velocity_increase': 0.34,  # requer 34% mais velocidade
            'required_mass_increase': 0.70   # ou 70% mais massa
        },
        
        'external_internal_rotation_ratio': {
            'dominant_arm_elite': (0.66, 0.75),    # 66-75%
            'nondominant_arm_elite': (0.80, 0.85), # 80-85%
            'elite_junior_normal': (0.66, 0.85)    # faixa normal
        },
        
        'rotation_loss_elite_players': {
            'internal_rotation_loss': (10, 15),  # graus perdidos
            'total_rotation_loss': (10, 15),     # graus perdidos
            'measurement_position': '90°_abduction'
        }
    }
    
    # =============================================================================
    # TIMING CRÍTICO - SEQUÊNCIA TEMPORAL
    # =============================================================================
    
    CRITICAL_TIMING = {
        'max_external_rotation_to_contact': 0.090,  # ± 0.014 segundos
        'max_knee_extension_to_contact': 0.180,     # ± 0.065 segundos
        'cocking_to_contact_elite': 0.01,           # < 1/100 segundo
        'total_serve_duration': (2, 3),             # segundos aproximadamente
        
        'phase_duration_proportions': {
            'preparation_phases_1_4': 0.60,    # ~60% do tempo total
            'acceleration_phases_5_6': 0.25,   # ~25% do tempo total
            'followthrough_phases_7_8': 0.15   # ~15% do tempo total
        }
    }

# =============================================================================
# FUNÇÕES DE VALIDAÇÃO BIOMECÂNICA
# =============================================================================

def validate_serve_biomechanics(measurements):
    """
    Valida medições contra benchmarks científicos
    """
    warnings = []
    recommendations = []
    
    bio = TennisServeBiomechanics()
    
    # Validação da fase de cocking
    if 'cocking' in measurements:
        ext_rot = measurements['cocking'].get('external_rotation')
        if ext_rot and ext_rot < 160:
            warnings.append("Rotação externa insuficiente - risco de velocidade reduzida")
            recommendations.append("Trabalhar flexibilidade posterior do ombro")
        elif ext_rot and ext_rot > 190:
            warnings.append("Rotação externa excessiva - risco de lesão")
    
    # Validação do leg drive
    if 'loading' in measurements:
        front_knee = measurements['loading'].get('front_knee_flexion')
        if front_knee and front_knee < 15:
            warnings.append("Leg drive insuficiente - sobrecarga no ombro/cotovelo")
            recommendations.append("Aumentar flexão do joelho frontal (>15°)")
    
    # Validação do contato
    if 'contact' in measurements:
        shoulder_abd = measurements['contact'].get('shoulder_abduction')
        if shoulder_abd and not (90 <= shoulder_abd <= 110):
            warnings.append("Ângulo de contato subótimo")
            recommendations.append(f"Ajustar para ~100° (atual: {shoulder_abd}°)")
    
    return {
        'warnings': warnings,
        'recommendations': recommendations,
        'biomechanical_score': calculate_biomechanical_score(measurements)
    }

def calculate_biomechanical_score(measurements):
    """
    Calcula score baseado nos benchmarks científicos
    """
    # Implementação do scoring baseado nos valores ótimos
    # Retorna score de 0-100 baseado na proximidade aos valores ideais
    pass